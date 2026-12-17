"""Paired fit of local residual projections and same-bank kernel controls."""
import numpy as np
from scipy.spatial import cKDTree
from .kernel import bank,features,system,standardized,grams


def candidates(s,z,sites):
    a,b=features(s,sites),features(z,sites)
    items=bank(a,b)
    # A function sampled on the same input grid can be compared directly.
    # On nonmatching grids retain only invariant moments above.
    if (s['x'].shape[1:]==z['x'].shape[1:] and s['xm'].all() and z['xm'].all()
            and all(np.array_equal(d['x'][...,:2],np.broadcast_to(s['x'][0,:,:2],d['x'][...,:2].shape))
                    for d in (s,z))):
        def value(d):
            return d['x'][...,2:].astype(float).reshape(len(d['x']),-1)
        g,h=grams(*standardized(value(s),value(z)))
        for lam in (1.e-6,.001,.1):
            items.extend([('funcLin'+str(lam),g,h,lam),
                          ('funcQuad'+str(lam),g+.25*g*g,h+.25*h*h,lam)])
    return items


def project(s,q,y,omit_site=False):
    """Same spatial alternatives in every arm. No target labels or task IDs."""
    n,m=q.shape[:2]
    L=len(y)
    result=np.empty((2,n,L,m,y.shape[2]))
    flat=q.reshape(-1,2)
    if (L>1 and (s['q']==s['q'][0]).all() and (s['w']==s['w'][0]).all()):
        # Dense interpolation matrix computed once on shared layouts.
        eye=np.eye(y.shape[1])[None]
        basis=project({k:s[k][:1] for k in ('q','w')},q,eye,omit_site)
        return np.einsum('anipj,bjc->anbpc',basis,y,optimize=True)
    for i in range(L):
        valid=s['w'][i]>0
        r=s['q'][i,valid]
        f=y[i,valid]
        if len(r)==0:
            raise ValueError('no support locations')
        d,j=cKDTree(r).query(flat,k=list(range(1,min(len(r),12+int(omit_site))+1)))
        if omit_site:
            if len(r)<2:raise ValueError('need two distinct sites')
            order=np.arange(min(len(r)-1,12))[None]+(d[:,:1]<1.e-6)
            d,j=(np.take_along_axis(v,order,axis=1) for v in (d,j))
            if (d[:,0]<1.e-6).any():raise ValueError('repeated support sites')
        w=s['w'][i,valid][j]
        exact=d[:,0]<1.e-6
        vals=f[j]
        for k,bw in enumerate((.025,.12)):
            weights=np.exp(-((d*d)-(d[:,:1]**2))/(2*bw*bw))*w
            weights/=weights.sum(1,keepdims=True)
            v=np.einsum('ij,ijd->id',weights,vals)
            v[exact]=vals[exact,0]
            result[k,:,i]=v.reshape(n,m,-1)
    return result


def design(s,z,y,pr,omit_site=False):
    """Candidate prediction tensor, in the same order as the fitted systems."""
    A=project(s,z,y,omit_site)
    m,b,c=len(pr),len(z),y.shape[-1]
    out=[(pr.transpose(1,0,2)@x.reshape(b,len(y),-1)).transpose(1,0,2).reshape(m,b,z.shape[1],c) for x in A]
    return np.concatenate(out)


def regions(q):
    # Overlapping partition of unity on a fixed grid in unit coordinates.
    loc=np.linspace(0,1,4)
    t=np.maximum(0.,1.-np.abs(q[...,None].astype(float).clip(0.,1.)-loc)*3)
    h=(t[...,0,:,None]*t[...,1,None,:]).reshape(*q.shape[:2],-1)
    return h/np.maximum(1.e-12,h.sum(2,keepdims=True))


def simplex(z):
    z=z-z.max(axis=0,keepdims=True)
    sorted_z=np.sort(z,axis=0)[::-1]
    threshold=(sorted_z.cumsum(0)-1.)/np.arange(1,len(z)+1)[:,None,None]
    return np.maximum(0.,z-threshold.max(0))


def stacked(err,w,phi,local):
    """Constrain each patch update in the metric of its transported field.

    Designs with matching predictions must have identical risk even if their
    coefficient vectors are far apart. Shrink the correction field itself.
    """
    m,n,p,c=err.shape
    area=phi.transpose(0,2,1)*w[:,None,:]
    if not local:
        area=np.broadcast_to(w[:,None,:]/phi.shape[-1],area.shape)
    # Scalar normalization has no effect on each simplex minimizer.
    E=err.transpose(3,0,1,2).reshape(c,m,n*p)
    E=E/np.maximum(np.sqrt((E**2).mean((1,2),keepdims=True)),1.e-12)
    G=E@((E*w.reshape(-1)).transpose(0,2,1))/n
    A=area.transpose(1,0,2).reshape(-1,n*p)/n
    # Normalize the initial step with a bound on the centered Hessian norm.
    def solve(H,linear,init,steps=64):
        linear=linear-linear[...,:1]
        H=H-H.mean(-1,keepdims=True)-H.mean(-2,keepdims=True)+H.mean((-1,-2),keepdims=True)
        rate=1./np.maximum(1.e-16,np.abs(H).sum(-1).max(-1))
        a=v=init
        for i in range(steps):
            g=(H@v.transpose(1,2,0)[...,None])[...,0]+linear
            z=simplex(v-(rate[...,None]*g).transpose(2,0,1))
            v=z+(z-a)*(i/(i+3.))
            a=z
        return a
    initial=np.full((m,c,1),1./m)
    intercept=solve(G[:,None],G.mean(-1)[:,None],initial,64 if local else 128)
    if not local:
        return np.broadcast_to(intercept,(m,c,phi.shape[-1]))
    C=np.stack([(E*region)@E.transpose(0,2,1) for region in A],axis=1)
    # Minimize local risk plus the global squared change in predicted fields.
    # A unit-strength prior corresponds to sqrt(n) shared pseudo-observations.
    tau=1./(phi.shape[-1]*np.sqrt(n))
    H=C+tau*G[:,None]
    baseline=(G@intercept.transpose(1,0,2))[...,0]
    linear=H.mean(-1)-tau*baseline[:,None]
    output=solve(H,linear,np.broadcast_to(intercept,(m,c,phi.shape[-1])))
    return output


def fit_mixture(errors,w,phi,style):
    # Estimate relative squared loss in space, with shrinkage to the global
    # estimate away from observed regions. Shape is candidate x channel x patch.
    m,n,p,c=errors.shape
    if style in ('stack','project'):
        return stacked(errors,w,phi,style=='project')
    prior=1./32
    area=phi.transpose(0,2,1)*w[:,None]
    area+=prior*w[:,None]
    if style in ('global','channel','contrast'):
        area=np.broadcast_to(w[:,None],area.shape)
    # Every method has the same prediction candidates and risk summaries.
    loss=np.einsum('mnpd,nrp->mdr',errors**2,area,optimize=True)
    best=loss.sum(1).argmin(0)
    if style=='global':
        return np.broadcast_to(np.eye(m)[best].T[:,None],loss.shape)
    if style in ('channel','patch'):
        return np.eye(m)[loss.argmin(0)].transpose(2,0,1)
    if style not in ('contrast','local'):
        raise ValueError(style)
    idx=loss.sum(1).argmin(0)
    weights=np.zeros_like(loss)
    for start in np.unique(idx):
        r=np.flatnonzero(idx==start)
        goal=-errors[start]
        delta=errors+goal
        def aggregate(v):
            return np.einsum('mnpd,nrp->mndr',v,area[:,r],optimize=True)
        dot=aggregate(goal*delta)
        power=aggregate(delta**2)
        minus=lambda z:z.sum(1,keepdims=True)-z
        loo=np.clip(minus(dot)/np.maximum(minus(power),1.e-24),0.,1.)
        gain=2*loo*dot-loo**2*power
        score=gain.mean(1)-gain.std(1)/np.sqrt(n)
        chosen=score.argmax(0)
        amount=np.clip(dot.sum(1)/np.maximum(power.sum(1),1.e-24),0.,1.)
        j,k=np.indices(chosen.shape)
        weights[chosen,j,r[k]]=amount[chosen,j,k]
        weights[start,:,r]+=(1.-weights[:,:,r].sum(0)).T
    return weights


def build(s,z,sites,omit_site=False):
    if 'y' in z:
        raise ValueError('query contains labels')
    y=s['y'].astype(float)
    mu=y[s['w']>0].mean(0)
    sd=np.maximum(y[s['w']>0].std(0),1.e-7)
    y=(y-mu)/sd
    items=candidates(s,z,sites)
    lo,pr=map(np.stack,zip(*(system(g,h,l) for _,g,h,l in items)))
    # Use a deterministic sparse quadrature for model selection only.
    # Fit and predict from all supplied measurement locations.
    p=s['q'].shape[1]
    ids=np.linspace(0,p-1,min(48,p),dtype=int)
    q=s['q'][:,ids]
    w=s['w'][:,ids]
    w=w/w.sum(1,keepdims=True)
    err=design(s,q,y,lo,omit_site)-y[:,ids]
    return y,mu,sd,pr,err,w,regions(q)


def combine(design_matrix,mix,basis):
    return np.einsum('mnpd,mdr,npr->npd',design_matrix,mix,basis,optimize=True)
