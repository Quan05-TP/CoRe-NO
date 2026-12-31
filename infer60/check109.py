"""Compare finite-hull support certificates to independent optimizers."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from . import guard109 as g


def test():
    rng=np.random.default_rng(741298)
    n,d=128,16
    x=rng.normal(size=(n,6,d))
    x[::2,2]=x[::2,0]
    x[::3,3]=.5*(x[::3,0]+x[::3,1])
    x[::7]=x[::7,:1]
    x[::13]=0.
    a=rng.normal(size=(n,3,d))
    a[:,1]=x.mean(1)
    a[:,2]=x[:,0]
    p=rng.uniform(size=(n,6))
    w=g.sets(p/p.sum(-1,keepdims=True))
    y,r=g.project(x,a,w)
    axis,lo,hi=g.certify(x,a,w,y)
    assert np.isfinite(axis).all()
    assert np.all(w[:,0]<=w[:,1])and w[:,2].all()
    assert lo.min()>=0. and np.all(hi+1.e-13>=lo)
    assert np.all(hi[:,2]<=hi[:,1]+1.e-12)and np.all(hi[:,1]<=hi[:,0]+1.e-12)
    assert hi[:,2,1:].max()<1.e-12
    gap=np.max(hi-lo)
    assert gap<1.e-9,gap
    err=0.
    for i in range(n):
        for j in range(len(g.MASS)):
            P=x[i,w[i,j]]
            k=len(P)
            def obj(q):return np.mean((q@P-a[i,0])**2)
            def jac(q):return 2.*(P@(q@P-a[i,0]))/d
            ans=minimize(obj,np.ones(k)/k,jac=jac,bounds=[(0.,1.)]*k,
                    method="SLSQP",constraints=[dict(type="eq",fun=lambda q:q.sum()-1.,
                    jac=lambda q:np.ones(k))],options={"ftol":1.e-13,"maxiter":250})
            assert ans.success
            err=max(err,abs(ans.fun-r[i,j,0]**2))
    assert err<1.e-8
    min_slack=0.
    for rad in g.RADII:
        move=g.safe(axis,lo,rad)
        ref=np.maximum(0.,lo-rad)**2
        for k in range(x.shape[1]):
            residual=x[:,None,k,None]-a[:,None]-rad*axis
            delta=g.norm(residual)**2-g.norm(residual-move)**2
            slack=(delta-ref)[w[:,:,k]]
            min_slack=min(min_slack,float(slack.min()))
            assert np.min(slack)>-1.e-12
    # Analytical contrast in a simple unknown direction with two sensors.
    q=np.array([1.,-1.])
    states=np.array([q,-2.*q,3.*q])
    choices=np.array([[[True,True,True],[True,False,True],[False,True,False]]])
    z,r=g.project(states[None],np.zeros((1,1,2)),choices)
    np.testing.assert_allclose(r.reshape(-1),[0.,1.,2.],atol=1.e-14)
    print("support",n,3*n,"gap",gap,"error",err,"slack",min_slack,flush=True)


if __name__=="__main__":test()
