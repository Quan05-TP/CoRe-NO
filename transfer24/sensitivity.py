"""Recoverable coordinates of a locally fitted acoustics model.

Let J map changes in hidden parameters to measured coordinates,
and K map the same changes to spatial or temporal response coordinates.
For ellipsoidal perturbations ||u||^2 + ||Ju||^2 / sigma^2 <= 1
the exact local worst case along coefficient a is

 sqrt(a^T K (I + J^T J / sigma^2)^(-1) K^T a).

This is a linearization, separate from fit residual, global ambiguity and
measurement noise. Unmodeled curvature can invalidate an extrapolation.
"""
from pathlib import Path
import sys,time
import numpy as np
from . import clocks as C, repair as Z, harmonic as H
E,R,B = C.E,C.R,C.B


def project(j,k,sd):
    # Here derivatives have the parameter dimension in the middle.
    if j.shape[:2]!=k.shape[:2] or np.any(sd<=0) or sd.shape!=(len(j),):
        raise ValueError("tangent shape")
    u = j/sd[:,None,None]
    m = np.eye(u.shape[1])+u@u.swapaxes(-1,-2)
    l = np.linalg.cholesky(m)
    a = np.linalg.solve(l,k)
    return a.swapaxes(1,2)@a


def packet(x,rows,mode,k,ratio=.001,include_defect=False):
    y,jac = E.fast(rows[:,3:3+3*k].reshape(len(x),k,3),rows[:,12],
                   mode,damping=rows[:,13],get_jac=True,fit_drag=True)
    if jac.shape!=(len(x),3*k+2,91):
        raise ValueError("unknowns")
    scale = np.r_[np.tile([3.5,3.5,2.],k),10.,20.]
    j = jac*scale[None,:,None]
    u,v = j[:,:,:75],j[:,:,75:]
    xi = np.sqrt((x*x).sum(1)).clip(1.e-10)
    defect = np.linalg.norm(x-y[:,:75],axis=1)
    sd = xi*ratio
    if include_defect:
        sd = np.sqrt(sd**2+defect**2)
    cov = project(u,v,sd)
    s = np.linalg.svd(u,compute_uv=False)
    obs = np.stack([s[:,0],s[:,-1]],axis=1)
    return cov,obs,defect/xi,y[:,75:]


def local(x,rows,mode,ratio=.001,include_defect=False,chunk=5):
    n = len(x)
    if rows.shape!=(n,30) or x.shape!=(n,75) or not np.isin(rows[:,2],[2,3]).all():
        raise ValueError("observation model")
    result = [np.empty(s) for s in ((n,16,16),(n,2),(n,),(n,16))]
    for k in (2,3):
        idx = np.flatnonzero(rows[:,2]==k)
        for h in range(0,len(idx),chunk):
            q = idx[h:h+chunk]
            rec = packet(x[q],rows[q],mode,k,ratio,include_defect)
            for src,dst in zip(rec,result):
                dst[q] = src
    if not np.allclose(result[-1],rows[:,14:],rtol=2.e-5,atol=2.e-8):
        raise ValueError("inconsistent profile")
    return result


def basis_ratio(m,y):
    q = H.divide(y)
    p = H.subspaces()
    a = np.einsum("bij,gij->bg",m,p)
    b = (q*q).sum(-1)
    return a.clip(0.)/b.clip(1.e-15)


def compare(x,rows,mode,y):
    from . import historical as G
    m,s,r,t = local(x,rows,mode,ratio=1.e-4)
    v,_,_,_ = local(x,rows,mode,ratio=1.e-4,include_defect=True)
    e = B.rms(y-t)/B.rms(y).clip(1.e-15)
    amp = (t*t).sum(1).clip(1.e-14)
    u = np.sqrt(np.trace(m,axis1=1,axis2=2)/amp)
    a = np.sqrt(np.trace(v,axis1=1,axis2=2)/amp)
    bounds = np.quantile(basis_ratio(v,t)**.5,[.5,.9,.99],axis=0)
    cond = s[:,0]/s[:,1].clip(1.e-12)
    print(mode,"relative",np.quantile(e,[.5,.95,.99,1.]))
    print("propagated",np.round(bounds,5))
    print("error, positives, AUC for condition, residual, local, inflated")
    for cut in (.00005,.0001,.001,.01,.1,1.):
        z = e<cut
        print(cut,z.sum(),np.round([G.auc(z,-q) for q in (cond,r,u,a)],4),flush=True)
    return dict(target=y,pred=t,ratio=e,cov=m,relaxed=v,sv=s,residual=r)


def study(work,home):
    from . import legacy as L
    x,d = L.history(work)
    y = d[:,-1,3:7,3:7].reshape(len(d),16).astype(float)
    for mode in B.MODES:
        z = x[:,B.geometry(mode)[1]].astype("f8")
        with np.load(home/f"repair_{mode}_1.npz",allow_pickle=False) as data:
            p = data["rows"]
        q = compare(z,p,mode,y)
        np.savez(home/f"local_{mode}.npz",**q)


if __name__=="__main__":
    study(*map(Path,sys.argv[1:]))
