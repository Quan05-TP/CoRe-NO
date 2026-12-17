"""Pair contrasts and observable response modes. No target field for fitting."""
from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist
from .continuation import fit_reference, matrices, augmented, local_ridge, optimize
from .response_prior import design
from .kernel import features,standardized


def inputs(s,z,sites):
    if 'y' in z or 'ay' in z:raise ValueError('pass anchors separately')
    st=fit_reference(s,z,sites)
    P,V,PP=matrices(s,st,st['q'],True)
    Q,U,QQ=matrices(s,st,z['q'],False)
    ext=local_ridge(s,z,st,sites)
    # Same calibration quadrature as the tensor product controls.
    sample=dict(s,q=st['q'],w=st['w'])
    X,Z=design(sample,z,sites)
    n,l,d=X.shape
    w=st['w']
    y=st['truth']
    # Blockwise leave-object-out response fits, with a common design.
    # On a shared grid the held location is removed for every object too.
    aux=[]; forward=[]
    for cols in (slice(None),[0]+list(range(10,d))):
        x=X[:,:,cols]
        b=Z[:,:,cols]
        live=x.reshape(-1,x.shape[-1]).std(0)>1.e-6
        live[0]=True
        x=x[:,:,live]
        b=b[:,:,live]
        gram=np.einsum('nl,nli,nlj->nij',w,x,x,optimize=True)
        rhs=np.einsum('nl,nli,nlc->nic',w,x,y,optimize=True)
        G=gram.sum(0)
        R=rhs.sum(0)
        penalty=np.eye(x.shape[-1])*max(n,np.trace(G)-n)
        penalty[0,0]=0.
        for lam in (.0003,.02,.4):
            H=G+lam*penalty
            forward.append(b@np.linalg.solve(H,R))
            if st['aligned']:
                val=np.empty_like(y)
                for j in range(l):
                    gj=np.einsum('ni,nj->nij',x[:,j]*w[:,j,None],x[:,j])
                    rj=np.einsum('ni,nc->nic',x[:,j]*w[:,j,None],y[:,j])
                    coef=np.linalg.solve(H-gram-gj.sum(0)+gj,R-rhs-rj.sum(0)+rj)
                    val[:,j]=np.einsum('nf,nfc->nc',x[:,j],coef)
            else:
                coef=np.linalg.solve(H-gram,R-rhs)
                val=x@coef
            aux.append(val)
    a=[augmented(P,V,'joint'),np.stack(aux)]
    b=[augmented(Q,U,'joint'),np.stack(forward)]
    if ext is not None:
        a.append(ext[0]);b.append(ext[1])
    if not st['aligned']:
        # Include the pooled spatial predictors using the same driver bank.
        a.append(PP[:,0]);b.append(QQ[:,0])
    f=np.column_stack(features(s,sites))
    f,_=standardized(f,f)
    dx=cdist(f,f)/np.sqrt(max(1,f.shape[1]))
    return st,np.concatenate(a),np.concatenate(b),dx


def edges(q,dx):
    """Pair different objects using both covariate and coordinate distances."""
    n,l=q.shape[:2]
    positive=dx[dx>1.e-8]
    ratio=dx/max(np.median(positive) if len(positive) else 1.,1.e-6)
    loc=q.reshape(-1,2)
    obj=np.arange(n*l)//l
    spatial=cdist(loc,loc)
    drive=ratio[obj[:,None],obj]
    score=(spatial/.15)**2+drive**2
    score[obj[:,None]==obj]=np.inf
    idx=score.argmin(1)
    distance=score[np.arange(len(idx)),idx]
    affinity=1./(1.+distance)
    return idx,affinity


def mixture(A,B,state,dx,mode):
    n,l,c=state['truth'].shape
    y,w=state['truth'],state['w']
    idx,aff=edges(state['q'],dx)
    pair=A.reshape(len(A),n*l,c)[:,idx].reshape(A.shape)
    other=y.reshape(n*l,c)[idx].reshape(y.shape)
    # Fit response to finite differences together with level, giving both
    # objectives equal numerical work, including the zero contrast control.
    diff=A-pair
    delta=y-other
    strength={'kernel':0.,'contrast':1.,'response':1.}[mode]
    loss=aff.reshape(n,l)
    if mode=='response':
        # Downweight a pair's unstable response in proportion to its
        # normalized difference energy. This only affects the contrast loss.
        energy=(delta**2).mean(2)
        loss=loss/(1.+energy/(.1+np.median(energy)))
    bank=np.concatenate((A,diff),axis=1)
    target=np.concatenate((y,delta),axis=0)
    wt=w
    for t in range(4):
        measure=np.concatenate((wt,strength*wt*loss),axis=0)
        coef=optimize(bank[:,None],None,target,measure,'stack',80)
        residual=y-np.einsum('inlc,ic->nlc',A,coef)
        mse=(w*(residual**2).mean(2)).sum(1,keepdims=True)
        wt=w/np.sqrt(mse+.05*mse.mean()+1.e-12)
    p=np.einsum('inlc,ic->nlc',B,coef)
    return p,residual,coef


def anchor_modes(st,fit,raw,query,ay):
    """Condition on a single outside-block measurement with support residuals.

    Estimate directional cross-covariance from local leave-out residual
    vectors and compare with intercept, stationary and scalar GP updates.
    """
    q=st['q']
    n,l,c=fit.shape
    a=query[:,-1]
    v=query[:,:-1]
    gap=np.linalg.norm(v-a[:,None],axis=-1)
    delta=(ay-st['mu'])/st['sd']-raw[:,-1:]
    base=raw[:,:-1]
    yield 'none',base
    yield 'offset',base+delta
    loc=q.reshape(-1,2)
    err=fit.reshape(-1,c)
    # Fit per-channel correlation decay on same-object residual pairs.
    cov=fit[:,:,None]*fit[:,None,:]
    dist=np.linalg.norm(q[:,:,None]-q[:,None,:],axis=3)
    choices=np.array([.02,.08,.16,.32,.64,1.28,10.])
    off=~np.eye(l,dtype=bool)
    power=np.mean(err**2,0).clip(1.e-10)
    corr=cov/power
    costs=[]
    for length in choices:
        costs.append(((corr[:,off]-np.exp(-dist[:,off,None]/length))**2).sum((0,1)))
    scale=choices[np.argmin(costs,axis=0)] if l>1 else np.full(c,.16)
    rho=np.exp(-gap[...,None]/scale)
    yield 'stationary',base+rho*delta
    # Nonstationary posterior using a dictionary of residual maps. Map
    # each reference field to both locations with identical smooth weights.
    r=query.reshape(-1,2)
    unique,inv=np.unique(r,axis=0,return_inverse=True)
    d=cdist(unique,loc).reshape(len(unique),n,l)
    bw=.15
    J=np.exp(-.5*((d-d.min(2,keepdims=True))/bw)**2)
    J/=J.sum(2,keepdims=True)
    F=np.einsum('unl,nlc->unc',J,fit)
    F=F[inv.ravel()].reshape(len(query),query.shape[1],n,c)
    va=F[:,-1]
    vf=F[:,:-1]
    cross=np.einsum('bmnc,bnc->bmc',vf,va)/n
    marginal=np.mean(va**2,1)
    gain=cross/(marginal[:,None]+.1*power)
    yield 'diagonal',base+gain*delta
    # Mean-centered residual responses are learned from pairs of objects.
    # Normalize each channel with respect to its own global uncertainty.
    norm=np.sqrt(power)
    centered=(F-F.mean(2,keepdims=True))/norm
    a0=centered[:,-1]
    H=np.einsum('bnc,bnd->bcd',a0,a0)/n
    covar=np.einsum('bmnc,bnd->bmcd',centered[:,:-1],a0)/n
    e,U=np.linalg.eigh(H)
    threshold=.20
    projected=np.einsum('bdc,bd->bc',U,delta[:,0]/norm)
    shrink=np.maximum(e,0.)/(np.maximum(e,0.)+threshold)
    invcoeff=projected*shrink/(np.maximum(e,0.)+threshold)
    coeff=np.einsum('bdc,bc->bd',U,invcoeff)
    update=np.einsum('bmcd,bd->bmc',covar,coeff)*norm
    yield 'modes',base+update
    # Propagate the remaining innovation with distance decay.
    innovation=delta-np.einsum('bcd,bd->bc',H,coeff)[:,None]*norm
    yield 'hybrid',base+update+rho*innovation


def evaluate(s,z,sites,anchored=False):
    if 'y' in z:raise ValueError('target field supplied')
    start=perf_counter()
    z=z.copy()
    if anchored:
        aq,ay=z.pop('aq'),z.pop('ay')
        if aq.shape[1]!=1:raise ValueError('one outside measurement required')
        z['q']=np.concatenate((z['q'],aq),1)
        z['w']=np.concatenate((z['w'],np.ones((len(aq),1))),1)
    st,A,B,dx=inputs(s,z,sites)
    common=perf_counter()-start
    for mode in (('kernel','response') if anchored else ('kernel','contrast','response')):
        t=perf_counter()
        raw,fit,_=mixture(A,B,st,dx,mode)
        spent=perf_counter()-t
        if not anchored:
            yield mode,raw*st['sd']+st['mu'],dict(seconds=common+spent,common=common,steps=320,atoms=len(A))
        else:
            tick=perf_counter()
            fields=dict(anchor_modes(st,fit,raw,z['q'],ay))
            elapsed=perf_counter()-tick
            for name,pred in fields.items():
                yield mode+'_'+name,pred*st['sd']+st['mu'],dict(
                    seconds=common+spent+elapsed,common=common,steps=320,atoms=len(A))
