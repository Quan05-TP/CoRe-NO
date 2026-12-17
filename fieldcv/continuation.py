"""Multiscale field extension on sparse, possibly nonmatching point sets.

The fitting interface never accepts validation outputs. Each candidate is a
tensor product of an object predictor and a spatial interpolant. The local
confidence of a field correction depends only on reference geometry.
"""
from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from .patches import candidates, simplex
from .kernel import system
from .external import local_ridge


def coords(q,kind):
    a=q.astype(float)
    if kind=='raw':return a
    if kind=='warp':return np.arcsin((2*a-1).clip(-1,1))/np.pi
    d=np.minimum(a,1.-a)
    if kind=='edge':return np.column_stack((a,2*d))
    if kind=='layer':return np.column_stack((a,np.exp(-10*d)))
    raise ValueError(kind)


def space_bank():
    return [(mapping,family,k,lam)
            for mapping in ['raw','warp','edge','layer']
            for family,k,lam in [('exp',.15,.01),('m32',.35,.005),('rbf',.55,.025)]]


def radial(dist,family,length):
    if family=='exp':return np.exp(-dist/length)
    if family=='m32':
        a=dist*(np.sqrt(3.)/length)
        return (1.+a)*np.exp(-a)
    if family=='rbf':return np.exp(-.5*(dist/length)**2)
    raise ValueError(family)


def kriging(r,points,y,spec,omit=False):
    """Ordinary kriging with constant trend. PRESS only for shared layouts."""
    mapping,family,k,lam=spec
    p=coords(r,mapping)
    G=radial(cdist(p,p),family,k)
    G.flat[::len(p)+1]+=lam
    inv=cho_solve(cho_factor(G,check_finite=False),np.eye(len(G)),check_finite=False)
    a=inv.sum(1)
    u=a.sum()
    offset=a/u
    B=inv-a[:,None]*offset[None]
    if omit:
        if len(p)<2 or not np.array_equal(points,r):
            raise ValueError('expected two or more common reference positions')
        pred=y-(B@y)/np.diag(B)[:,None]
        # For ordinary kriging the conditional variance of a left-out
        # observation includes its own measurement nugget.
        var=1./np.diag(B)-lam
    else:
        H=radial(cdist(coords(points,mapping),p),family,k)
        pred=H@(B@y)+offset@y
        var=1.-np.einsum('ij,ij->i',H@inv,H)+(1.-H@a)**2/u
    return pred,np.maximum(var,0.)


def driver(s,z,sites):
    items=candidates(s,z,sites)
    # Driver maps plus an intercept-only control.
    names=['mean-lin0.01','mean-quad0.01','shape-lin0.01','shape-rbf0.1',
           'funcLin0.001','funcQuad0.001']
    pairs=[system(g,h,lam) for name,g,h,lam in items if name in names]
    n=len(s['x'])
    pairs.insert(0,((1.-np.eye(n))/(n-1),np.full((len(z['x']),n),1./n)))
    return tuple(map(np.stack,zip(*pairs)))


def common_layout(s):
    return (s['w']>0).all() and (s['q']==s['q'][0]).all()


def fit_reference(s,z,sites):
    if 'y' in z:raise ValueError('forbidden target labels')
    if len(s['x'])<3:raise ValueError('insufficient objects')
    mask=s['w']>0
    if not mask.any(1).all():raise ValueError('empty observations')
    mu=s['y'][mask].astype(float).mean(0)
    sd=s['y'][mask].astype(float).std(0).clip(1.e-7)
    y=(s['y'].astype(float)-mu)/sd
    if not np.isfinite(y[mask]).all():raise ValueError('invalid measurements')
    lo,pr=driver(s,z,sites)
    aligned=common_layout(s)
    # Uniform quadrature among observed positions for spatial calibration,
    # keeping the original weights on the selected subset.
    n=len(y)
    count=min(18,int(mask.sum(1).min())) if not aligned else mask.shape[1]
    ii=np.array([np.flatnonzero(r)[np.linspace(0,r.sum()-1,count,dtype=int)] for r in mask])
    rows=np.arange(n)[:,None]
    w=s['w'][rows,ii]
    w=w/w.sum(1,keepdims=True)
    q=s['q'][rows,ii]
    truth=y[rows,ii]
    return dict(y=y,mu=mu,sd=sd,lo=lo,pr=pr,aligned=aligned,w=w,q=q,truth=truth)


def matrices(s,state,q,train):
    """Build candidate fields with identical data and spatial fits for all arms."""
    y=state['y']
    specs=space_bank()
    alpha=state['lo'] if train else state['pr']
    D,N,R=alpha.shape
    C=y.shape[-1]
    M=q.shape[1]
    if state['aligned']:
        x=s['q'][0]
        # Shared reference grid. Predict fields for all reference objects at
        # once, then apply the object interpolation weights.
        pts=x if train else np.unique(q.reshape(-1,2),axis=0)
        Y=y.transpose(1,0,2).reshape(len(x),R*C)
        idx=None if train else np.unique(q.reshape(-1,2),axis=0,return_inverse=True)[1].reshape(N,M)
        P,V=[],[]
        for spec in specs:
            a,v=kriging(x,pts,Y,spec,train)
            raw=a.reshape(len(pts),R,C).transpose(1,0,2).reshape(R,-1)
            vals=(alpha@raw).reshape(D,N,len(pts),C)
            if train:
                P.append(vals)
                V.append(np.broadcast_to(v,(N,M)))
            else:
                P.append(vals[:,np.arange(N)[:,None],idx])
                V.append(v[idx])
        shared=np.stack(P)
        return shared,np.stack(V),shared
    # Nonmatching grids. Entire objects are held out. There is no target
    # location in the visible measurements on the actual validation set.
    # Restrict expensive pair evaluations to participating objects.
    pts,idx=np.unique(q.reshape(-1,2),axis=0,return_inverse=True)
    idx=idx.reshape(N,M)
    P=np.empty((len(specs),D,N,M,C))
    pooled=np.empty_like(P)
    V=np.empty((len(specs),N,M))
    for k,spec in enumerate(specs):
        fields=np.empty((R,len(pts),C))
        var=np.empty((R,len(pts)))
        for i in range(R):
            valid=s['w'][i]>0
            fields[i],var[i]=kriging(s['q'][i,valid],pts,y[i,valid],spec)
        for j in range(0,N,32):
            sl=slice(j,j+32)
            A=fields[:,idx[sl]].transpose(1,0,2,3).reshape(len(idx[sl]),R,M*C)
            P[k,:,sl]=(alpha[:,sl].transpose(1,0,2)@A).transpose(1,0,2).reshape(D,len(idx[sl]),M,C)
            V[k,sl]=np.einsum('nr,rnp->np',alpha[0,sl],var[:,idx[sl]])
            # Local precision-weighted projection of the common field.
            # Correct signed driver contrasts by their propagated variance.
            # Leave the uniform reference set fixed, including the zero
            # coefficient of the held-out object in PRESS.
            uncertainty=var[:,idx[sl]].transpose(1,0,2)
            uni=alpha[0,sl,:,None]
            r=uni/(.01+uncertainty)
            r/=r.sum(1,keepdims=True)
            bg=np.einsum('brp,brpc->bpc',r,A.reshape(len(idx[sl]),R,M,C))
            shift=alpha[:,sl]-alpha[0,sl]
            extra=np.einsum('dbr,brp->dbp',shift**2,uncertainty+.01)
            precision=np.einsum('brp,brp->bp',r*r,uncertainty+.01)
            strength=1./np.sqrt(1.+extra/(precision[None]*R))
            pooled[k,:,sl]=bg[None]+strength[...,None]*(P[k,:,sl]-P[k,0:1,sl])
    return P,V,pooled


def augmented(P,V,style):
    K,D,N,L,C=P.shape
    if style=='joint':
        return P.reshape(K*D,N,L,C)
    # Project each spatial contrast onto the part supported by observations.
    # Large kriging variance pulls the fine-scale spatial correction toward
    # a shared, smoother field. The weight is local and label-independent.
    base=P[2::3].mean(0)
    support=np.exp(-2.*V)[:,None,:,:,None]
    raw=P if style=='separate' else base[None]+support*(P-base[None])
    mean=raw[:,0]
    delta=raw[:,1:]-raw[:,:1]
    return np.concatenate((mean,np.zeros_like(mean[:1]),delta.reshape(-1,N,L,C)))


def optimize(P,V,truth,w,arm,steps):
    split=arm in ('separate','resolved')
    style=arm if split else 'joint'
    F=augmented(P,V,style).copy()
    k=len(P)
    m,n,l,c=F.shape
    if split:F[:k]-=truth
    else:F-=truth
    E=(F*np.sqrt(w[None,:,:,None])).transpose(3,0,1,2).reshape(c,m,n*l)
    G=E@E.transpose(0,2,1)/n
    groups=[slice(0,k),slice(k,None)] if split else [slice(None)]
    if not split:
        score=G.diagonal(axis1=1,axis2=2)
        choice=score.argmin(1)
        if arm=='global':choice=np.full(c,score.sum(0).argmin())
        start=np.eye(m)[choice].T
        if arm in ('global','channel'):return start
    else:
        delta=F[k:]
        # Same feasible initialization as the best whole predictor.
        values=np.concatenate((F[:k],(F[:k,None]+delta[1:].reshape(k,-1,n,l,c)).reshape(-1,n,l,c)))
        idx=((values**2)*w[None,:,:,None]).sum((1,2)).argmin(0)
        start=np.zeros((m,c))
        start[np.where(idx<k,idx,(idx-k)//(P.shape[1]-1)),np.arange(c)]=1.
        start[np.where(idx<k,k,idx+1),np.arange(c)]=1.
    H=G.copy()
    center=np.ones_like(start)
    for sl in groups:center[sl]/=len(center[sl])
    linear=np.einsum('cij,jc->ic',G,center)
    for sl in groups:
        H[:,:,sl]-=H[:,:,sl].mean(2,keepdims=True)
        H[:,sl,:]-=H[:,sl,:].mean(1,keepdims=True)
        linear[sl]-=linear[sl].mean(0,keepdims=True)
    rate=1./np.maximum(np.abs(H).sum(2).max(1),1.e-15)
    score=lambda a:(np.einsum('cij,jc->ic',G,a)*a).sum(0)
    best=v=a=start
    value=score(a)
    for i in range(steps):
        z=v-rate*(np.einsum('cij,jc->ic',H,v)+linear)
        for sl in groups:z[sl]=simplex(z[sl,:,None])[:,:,0]
        v=z+(z-a)*(i/(i+3.))
        a=z
        cost=score(a)
        best=np.where((cost<value)[None],a,best)
        value=np.minimum(value,cost)
    if any(not np.allclose(best[sl].sum(0),1.) for sl in groups):
        raise ArithmeticError('invalid coefficients')
    return best


def crossfit_extension(P,Q,V,U,extra,truth,w,kind):
    A=augmented(P,V,'joint')
    B=augmented(Q,U,'joint')
    if extra is not None:
        A=np.concatenate((A,extra[0]))
        B=np.concatenate((B,extra[1]))
    if kind=='external320':
        coef=optimize(A[:,None],V,truth,w,'stack',320)
        return np.einsum('knpc,kc->npc',B,coef)
    if kind=='adaptive':
        # Fit two resolution regimes, estimating reliability only from the
        # leave-out reference geometry. Extrapolate with a constant tail
        # beyond the observed range of kriging uncertainties.
        lo,hi=np.quantile(V.mean(0),[.2,.8])
        def gate(x):
            if hi-lo<1.e-9:return np.full_like(x[0],.5)
            return ((x.mean(0)-lo)/(hi-lo)).clip(0.,1.)
        a,b=gate(V),gate(U)
        out=np.zeros_like(B[0])
        for confidence,blend in ((1-a,1-b),(a,b)):
            # Keep some overlap around each regime. Reweight to approximate
            # the mean per-object RMSE, not just the largest residuals.
            measure=w*(.2+confidence)
            c=optimize(A[:,None],V,truth,measure,'stack',80)
            residual=truth-np.einsum('knpc,kc->npc',A,c)
            mse=(w*(residual**2).mean(2)).sum(1,keepdims=True)
            wt=measure/np.sqrt(mse+.05*mse.mean()+1.e-12)
            c=optimize(A[:,None],V,truth,wt,'stack',80)
            out+=blend[...,None]*np.einsum('knpc,kc->npc',B,c)
        return out
    # Orthogonally decompose object variation and common spatial structure.
    # Only on aligned grids can we directly compare the same sites.
    axes=1 if extra is None else 2
    err=A-truth[None]
    if axes==1:
        mean=err.mean(1,keepdims=True)
        common=mean[:,0]
        diff=err-mean
        coef0=optimize(common[:,None,None],V,np.zeros_like(common[:1]),w[:1],'stack',64)
        coef1=optimize(diff[:,None],V,np.zeros_like(truth),w,'stack',64)
        # Spatial maps at the same sites for every query are reconstructed
        # directly by the uniform driver and its corresponding contrasts.
        b=B.reshape(len(Q),Q.shape[1],*B.shape[1:])
        base=np.broadcast_to(b[:,:1],b.shape).reshape(B.shape)
        return (np.einsum('knpc,kc->npc',base,coef0)+
                np.einsum('knpc,kc->npc',B-base,coef1))
    # Direction in function space from the interpolated driver field toward
    # a local external reconstruction. Fit a signed residual slope using
    # per-object leave-out predictions and shrink to zero under instability.
    def matched(R,T,k):
        c=optimize(R[:,None],V,truth,w,'stack',k)
        return (np.einsum('knpc,kc->npc',R,c),np.einsum('knpc,kc->npc',T,c))
    first,firstq=matched(A[:-3],B[:-3],96)
    ext,extq=matched(A[-3:],B[-3:],64)
    delta=ext-first
    dot=((truth-first)*delta*w[...,None]).sum(1)
    norm=(delta**2*w[...,None]).sum(1)
    slope=np.clip(dot.sum(0)/norm.sum(0).clip(1.e-12),0.,1.)
    omit=np.clip((dot.sum(0)-dot)/(norm.sum(0)-norm).clip(1.e-12),0.,1.)
    gain=2*omit*dot-omit**2*norm
    slope=np.where(gain.mean(0)>gain.std(0)/np.sqrt(len(gain)),slope,0.)
    return firstq+slope*(extq-firstq)


def evaluate(s,z,sites=0):
    start=perf_counter()
    state=fit_reference(s,z,sites)
    P,V,PP=matrices(s,state,state['q'],True)
    Q,U,QQ=matrices(s,state,z['q'],False)
    extra=local_ridge(s,z,state,sites)
    shared=perf_counter()-start
    for arm,steps in [('global',0),('channel',0),('stack',160),('stack320',320),
                      ('separate',160),('resolved',160),('pooled320',320),('support',128)]:
        t=perf_counter()
        pooled=arm in ('support','pooled320')
        style='separate' if arm=='support' else arm
        coef=optimize(PP if pooled else P,V,state['truth'],state['w'],style,steps)
        mode=style if style in ('separate','resolved') else 'joint'
        pred=np.einsum('knpc,kc->npc',augmented(QQ if pooled else Q,U,mode),coef)*state['sd']+state['mu']
        elapsed=perf_counter()-t
        yield arm,pred,U,dict(seconds=shared+elapsed,common=shared,exclusive=elapsed,
                              drivers=Q.shape[1],spatial=len(Q),steps=steps)
    for arm,steps in [('external320',320),('contrast',128 if extra is None else 160),('adaptive',320)]:
        t=perf_counter()
        pred=crossfit_extension(P,Q,V,U,extra,state['truth'],state['w'],arm)
        pred=pred*state['sd']+state['mu']
        elapsed=perf_counter()-t
        yield arm,pred,U,dict(seconds=shared+elapsed,common=shared,exclusive=elapsed,
                              drivers=Q.shape[1],spatial=len(Q),steps=steps)
