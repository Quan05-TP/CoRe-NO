"""Location-dependent external observations, shared by all compared models."""
import numpy as np
from scipy.spatial.distance import cdist


def local_features(d,q,sites):
    x=d['x'].astype(float)
    # Do not assume a boundary in the 2-D plane for a time-series driver.
    # Constant and univariate inputs still support a spatially varying trend.
    out=[]
    for i,a in enumerate(x):
        t=a[d['xm'][i]]
        v=t[:,2:]
        r=q[i].astype(float)
        pos=t[:,:2]
        D=cdist(r,pos)
        off=r-pos[D.argmin(1)]
        phi=[r,off,D.min(1,keepdims=True),np.minimum(r,1-r),r*(1-r),np.abs(off)]
        fields=[(v,D)]
        if sites:
            step=d['sy'].shape[1]//sites
            fields.append((d['sy'][i,::step].astype(float),cdist(r,d['sx'][i,::step])))
        for values,dist in fields:
            phi.append(np.broadcast_to(values.mean(0),(len(r),values.shape[1])))
            # Kernel means anchored at the query, and signed dyadic contrasts.
            last=None
            for scale in (.40,.16,.064,.0256):
                w=np.exp(-(dist**2-dist.min(1,keepdims=True)**2)/(2*scale**2))
                avg=w@values/w.sum(1,keepdims=True)
                phi.append(avg if last is None else avg-last)
                last=avg
        out.append(np.concatenate(phi,1))
    return np.stack(out)


def bases(a,b):
    x=a.reshape(-1,a.shape[-1])
    center=x.mean(0)
    sd=x.std(0)
    live=sd>1.e-5*(1.+abs(center))
    def embed(v):
        return ((v[...,live]-center[live])/sd[live]).clip(-6.,6.)
    A,B=embed(a),embed(b)
    # Shared leading axes, derived exclusively from reference inputs.
    flat=A.reshape(-1,A.shape[-1])
    vals,U=np.linalg.eigh(flat.T@flat/len(flat))
    U=U[:,vals>1.e-6][:,-10:]
    def expand(v):
        h=v@U/np.sqrt(max(v.shape[-1],1))
        i,j=np.triu_indices(h.shape[-1])
        return np.concatenate((np.ones(v.shape[:-1]+(1,)),v,h[...,i]*h[...,j]),-1)
    return expand(A),expand(B)


def local_ridge(s,z,state,sites):
    # Fixed-design block PRESS removes all reference responses of the held-out
    # object. On aligned grids the same spatial site must be removed across
    # the other objects too. Use the spatial leave-site-out folds there.
    # The aligned variant never uses the held-out object's own driver-fitted
    # residual, but a separate fold is required for joint exclusion.
    if state['aligned']:
        return None
    a=local_features(s,state['q'],sites)
    b=local_features(z,z['q'],sites)
    A,B=bases(a,b)
    n,l,d=A.shape
    target=state['truth']
    X=A.reshape(-1,d)
    Y=target.reshape(n*l,-1)
    w=state['w'].reshape(-1,1)
    gram=X.T@(w*X)
    rhs=X.T@(w*Y)
    cross=[];forward=[]
    for r in (.0002,.01,.25):
        penalty=np.eye(d)*n*r
        penalty[0,0]=0.
        inv=np.linalg.solve(gram+penalty,np.eye(d))
        coef=inv@rhs
        eval_y=B@coef
        H=(A@inv)@A.transpose(0,2,1)*state['w'][:,None,:]
        residual=np.linalg.solve(np.eye(l)[None]-H,target-A@coef)
        cross.append(target-residual)
        forward.append(eval_y)
    return np.stack(cross),np.stack(forward)
