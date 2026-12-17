"""Transfer spatial holdout risk according to the gap to the nearest label."""
from time import perf_counter
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from .block_model import folds, basis, combine
from .continuation import space_bank, coords, radial


def bank(X,Z,q,query,w,y,axis):
    """Finite feature kernels, normalized spatial kernels and driver residuals."""
    valid=w>0
    ids=np.flatnonzero(valid.ravel())
    n,l,c=y.shape
    u=q[valid].astype(float)
    v=query.reshape(-1,2).astype(float)
    tx=X[valid]
    tz=Z.reshape(-1,Z.shape[-1])
    obs=y[valid]
    weight=w[valid]
    obj=(ids//l)%4
    # Draw contiguous thirds along the missing dimension. Add an orthogonal
    # partition on 2-D designs when the coordinate varies there.
    variants=[folds(q,valid,k) for k in (axis,1-axis)]
    variants=[bands for bands in variants if bands]
    schedules=[[valid]]+variants
    specs=[]
    for j,bands in enumerate(schedules):
        for g in np.unique(obj):
            use=obj!=g
            for band in bands:
                h=band[valid]
                tr=use&~h if j else use
                te=h&~use
                if not te.any():continue
                if not tr.any():tr=use
                specs.append((j,tr,te))
    m=len(schedules)
    dist=np.zeros((m,len(ids)))
    # Fit shared geometric bases once on visible covariates only.
    centers=np.unique(u,axis=0)
    if len(centers)>48:
        pick=[0]
        nearest=np.full(len(centers),np.inf)
        for _ in range(47):
            nearest=np.minimum(nearest,((centers-centers[pick[-1]])**2).sum(1))
            pick.append(int(nearest.argmax()))
        centers=centers[pick]
    def designs(a,p):
        d=a[:,10:16]
        local=a[:,24:]
        yield a[:,:1]
        yield a
        yield np.column_stack((a[:,:1],d,local,a[:,8:10],.2*a[:,1:8]))
        yield np.column_stack((a[:,:1],d))
        for spec in space_bank():
            style,family,length,_=spec
            loc=coords(centers,style)
            gram=radial(cdist(loc,loc),family,length)+np.eye(len(loc))*.001
            L=np.linalg.cholesky(gram)
            k=radial(cdist(coords(p,style),loc),family,length)
            phi=np.linalg.solve(L,k.T).T
            yield np.column_stack((np.ones(len(p)),phi))
            yield np.column_stack((np.ones(len(p)),phi,
                                   .25*d,.25*(phi[:,:,None]*d[:,None,:1]).reshape(len(p),-1)))
    def fit(a,b,tr,te,lam):
        r=a[tr]
        g=(r.T*weight[tr])@r
        rhs=(r.T*weight[tr])@obs[tr]
        scale=max(g[0,0],np.trace(g)-g[0,0])
        g.flat[::len(g)+1]+=scale*lam
        g[0,0]-=scale*lam
        coef=cho_solve(cho_factor(g,check_finite=False),rhs,check_finite=False)
        return (b if te is None else a[te])@coef
    for j,tr,te in specs:
        dist[j,te]=cKDTree(u[tr]).query(u[te])[0]
    cv=[];ev=[]
    for k,(a,b) in enumerate(zip(designs(tx,u),designs(tz,v))):
        for lam in ((.0002,.01,.2) if k in (1,2,3) else (.001,)):
            p=np.zeros((m,len(obs),c))
            for j,tr,te in specs:
                p[j,te]=fit(a,b,tr,te,lam)
            cv.append(p)
            ev.append(fit(a,b,np.ones(len(ids),bool),None,lam))
    return np.stack(cv),np.stack(ev),dist,ids,cKDTree(u).query(v)[0]


def mix(cv,ev,w,y,ids,importance):
    k,m,b,c=cv.shape
    target=np.tile(y,(m,1,1))
    ix=(ids[None]+np.arange(m)[:,None]*w.size).ravel()
    base=np.zeros(target.shape[:2])
    base.ravel()[ix]=(importance*w.ravel()[ids]).ravel()
    weights=base
    norm=y[w>0].std(0).clip(1.e-7)
    flat=cv.reshape(k,m*b,c)
    for it in range(4):
        coeff=combine(flat,target,weights,ix,80)
        if it<3:
            residual=(np.einsum('ksc,kc->sc',flat,coeff)-target.reshape(-1,c)[ix])/norm
            loss=np.bincount(ix//w.shape[1],weights=(residual**2).mean(1)*base.ravel()[ix],
                             minlength=len(target)).reshape(m,len(y)).sum(0)
            weights=base/np.tile(np.sqrt(loss+.05*loss.mean()+1.e-12),m)[:,None]
    return np.einsum('ksc,kc->sc',ev,coeff)


def evaluate(s,z,sites,axis):
    if 'y' in z:raise ValueError('forbidden target labels')
    start=perf_counter()
    X,Z=basis(s,z,sites)
    y=np.where(s['w'][...,None]>0,s['y'],0.).astype(float)
    q=np.where(z['w'][...,None]>0,z['q'],0.)
    cv,ev,gap,ids,query_gap=bank(X,Z,s['q'],q,s['w'],y,axis)
    common=perf_counter()-start
    for arm in ('matched','uniform','bridge'):
        t=perf_counter()
        weights=np.ones_like(gap)
        if arm=='matched':weights[1:]=0.
        if arm=='bridge':
            # Smooth nearest-observation distance matching. No target
            # labels enter the query histogram or the accuracy objective.
            hist=np.quantile(query_gap[z['w'].ravel()>0],[.1,.3,.5,.7,.9])
            affinity=np.exp(-.5*((np.log(.025+gap[:,:,None])-
                                 np.log(.025+hist))/.7)**2).mean(2)
            weights=.12+affinity
        pred=mix(cv,ev,s['w'],y,ids,weights)
        pred=pred.reshape(*q.shape[:2],-1)
        dt=perf_counter()-t
        yield arm,pred,dict(common=common,seconds=common+dt,exclusive=dt,
                             bands=len(gap)-1,atoms=len(cv),steps=320)
