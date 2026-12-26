"""Decide whether a field update can beat a fixed reference for every alternative.

No fitting, known system identifier or confidential data. Each row
is a candidate response minus the same benchmark forecast. Coordinate
RMS is the metric. The dual witness is a sparse mixture of candidates.
"""
from typing import NamedTuple
import numpy as np


class Bound(NamedTuple):
    action: np.ndarray
    lo: float
    hi: float
    indices: np.ndarray
    weights: np.ndarray


def inputs(fields):
    x=np.asarray(fields,float)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError("finite nonempty matrix required")
    norm=np.sqrt(np.mean(x*x,1))
    unit=norm.max()
    if not np.isfinite(unit):
        raise ValueError("scale the response unit first")
    if not unit:unit=1.
    return x/(unit*np.sqrt(x.shape[1])),unit,norm


def _face(x,t,w):
    # Minimize |sum p_i x_i|^2 - sum p_i t_i on the affine hull.
    # If the support is affine dependent, first pivot to a smaller
    # face without increasing the objective. A dependent row can
    # have a different linear cost at the same barycenter.
    if len(x)==1:return np.ones(1)
    d=x[1:]-x[:1]
    u,s,v=np.linalg.svd(d,full_matrices=len(d)>d.shape[1])
    eps=max(1.,s[0])*8.e-14
    if len(d)>len(s) or s[-1]<eps:
        h=np.r_[-u[:,-1].sum(),u[:,-1]]
        if h@t<0.:h=-h
        use=h<0.
        return w+h*np.min(-w[use]/h[use])
    rhs=.5*(t[1:]-t[0])-d@x[0]
    c=u@((u.T@rhs)/s**2)
    return np.r_[1.-c.sum(),c]


def _power(x,t,eps=2.e-12):
    # Returns an approximate saddle point and a checked primal-dual
    # gap. The primal is min_a max_i |a|^2 - 2 a.x_i + t_i.
    i=int(np.argmin((x*x).sum(1)-t))
    use=np.array([i],dtype=int)
    w=np.ones(1)
    for _ in range(64*(1+x.shape[1])):
        a=w@x[use]
        v=t-2.*(x@a)
        j=int(v.argmax())
        gap=float(v[j]-w@v[use])
        if gap<=eps:return a,use,w
        if j in use:break
        use=np.r_[use,j]
        w=np.r_[w,0.]
        for _ in range(x.shape[1]+4):
            p=_face(x[use],t[use],w)
            if p.min()>1.e-14:
                w=p/p.sum()
                break
            if p.min()<0.:
                take=p<0.
                r=np.min(w[take]/(w[take]-p[take]))
                w=w+r*(p-w)
            else:w=p
            keep=w>1.e-14
            w=w[keep]/w[keep].sum()
            use=use[keep]
        else:break
    raise ArithmeticError("power center did not converge")


def absolute(fields,uncertainty=0.):
    """Largest simultaneous decrease of squared RMS, incl. common RMS balls."""
    if not (np.isfinite(uncertainty) and uncertainty>=0.):raise ValueError("negative uncertainty")
    x,s,_=inputs(fields)
    a,i,w=_power(x,np.zeros(len(x)))
    h=np.linalg.norm(a)
    r=uncertainty/s
    upper=(max(h-r,0.)*s)**2
    v=a*(max(1.-r/h,0.) if h>0. else 0.)
    lower=float(2.*(x@v).min()-v@v-2.*np.linalg.norm(v)*r)*s*s
    if lower<=0.:v=v*0.;lower=0.
    assert lower<=upper+1.e-10*s*s
    return Bound(v*s*np.sqrt(x.shape[1]),lower,upper,i,w)


def relative(fields,tol=2.e-10):
    """Largest guaranteed fractional decrease of *squared* RMS over points.

    This is not percent change in the mean. A zero reference residual
    forbids strict improvement. For that case report 0 by convention.
    """
    x,s,n=inputs(fields)
    if n.min()==0.:
        return Bound(np.zeros(x.shape[1]),0.,0.,np.array([n.argmin()]),np.ones(1))
    h=(x*x).sum(1)
    beta=0.
    best=1.
    lo=0.
    out=x[0]*0.
    for _ in range(64):
        a,i,w=_power(x,beta*h,eps=min(2.e-12,tol*.25*h.min()))
        u=(a@a)/(w@h[i])
        if u<=best or beta==0.:
            j,q=i,w
            best=min(best,u)
        p=float(np.min((2.*(x@a)-a@a)/h))
        if p>lo:out=a;lo=p
        if best-lo<=tol:break
        beta=best
    else:raise ArithmeticError("relative gap above tolerance")
    assert lo<=best+1.e-10
    return Bound(out*s*np.sqrt(x.shape[1]),min(1.,lo),best,j,q)


def score(fields,p):
    """Per-row RMS gain in response units and squared RMS gain in fraction."""
    f=np.asarray(fields,dtype=float)
    n=(f*f).mean(1)
    e=((f-p)**2).mean(1)
    out=np.full_like(n,np.nan)
    np.divide(n-e,n,out=out,where=n>0.)
    return np.sqrt(n)-np.sqrt(e),out


def test():
    from scipy.optimize import minimize
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        rng=np.random.default_rng(390185)
        basic=[[1.],[3.]]
        np.testing.assert_allclose(absolute(basic).action,[1.])
        np.testing.assert_allclose(relative(basic).action,[1.5])
        assert abs(relative(basic).lo-.75)<1.e-12
        assert abs(absolute(basic,.1).lo-.81)<1.e-12
        assert absolute([[1.],[-.01]]).lo==0.
        assert relative([[0.],[1.]]).hi==0.
        assert absolute([[0.],[0.]]).hi==0.
        tri=np.array([[1.,0.],[-.5,np.sqrt(.75)],[-.5,-np.sqrt(.75)]])
        assert relative(tri).hi<1.e-12
        for i in range(3):
            assert abs(relative(np.delete(tri,i,axis=0)).lo-.25)<1.e-12
        for n in (1,3,6,28,150):
            for d in (1,2,5,16):
                for shift in (0.,.6,2.):
                    f=rng.normal(size=(n,d))+shift
                    if n>2:f[2]=f[1]
                    if n>4:f[4]=.7*f[0]+.3*f[1]
                    for b in (absolute(f),absolute(f,.2),relative(f)):
                        assert len(b.indices)<=d+1 and np.all(b.weights>=0.)
                        assert b.hi-b.lo<5.e-9
                        np.testing.assert_allclose(b.weights.sum(),1.,atol=1.e-12)
                    z=relative(f)
                    np.testing.assert_allclose(score(f,z.action)[1].min(),z.lo,atol=1.e-10)
                    f0=f[z.indices]
                    a=z.weights@f0
                    H=(f0*f0).mean(1)
                    np.testing.assert_allclose((a@a/d)/(H@z.weights),z.hi,atol=1.e-10)
                    # Independent epigraph solve at small sizes.
                    if n<=28:
                        den=(f*f).mean(1)
                        def gap(v):return (v[-1]*den-((f-v[:-1])**2).mean(1))
                        def jac(v):return np.column_stack([2*(f-v[:-1])/d,den])
                        res=minimize(lambda v:v[-1],np.r_[np.zeros(d),1.],method="SLSQP",
                            jac=lambda v:np.r_[np.zeros(d),1.],
                            constraints=dict(type="ineq",fun=gap,jac=jac),
                            options=dict(maxiter=300,ftol=1.e-11))
                        assert res.success and abs(res.fun-1.+z.hi)<1.e-6
        print("verified signed ratios and tolerances, 60 problems plus zero and three-way ambiguity")


if __name__=="__main__":test()
