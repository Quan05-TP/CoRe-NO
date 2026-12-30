"""Uniform worst-case radius for a local linear response class.

Independent of the evaluation programmer's choice of kernels. Reports
both a feasible upper certificate and a feasible primal lower certificate,
instead of counting convergence of an optimizer as evidence of sharpness.
"""
import numpy as np
from scipy.optimize import linprog


def exact(x,z,eps=1.e-10):
    """Orthogonal residual when proxy fits are exact, ||T|| <= 1."""
    c=np.linalg.lstsq(x.T,z,rcond=eps)[0]
    return c,float(np.linalg.norm(z-x.T@c))


def radius(x,z,uncertainty,L=1.,rounds=192):
    """A bracket from a cutting-plane relaxation and its dual.

    Uncertainty and the operator budget are supplied, never estimated
    from an evaluation target. Clients should inspect both ends.
    """
    assert x.ndim==2 and z.shape==(x.shape[1],) and np.isfinite(x).all()
    assert np.isfinite(z).all() and L>0
    delta=np.broadcast_to(np.asarray(uncertainty,"d"),(len(x),))
    assert (delta>0).all()and np.isfinite(delta).all()
    x,z=x.astype("d"),z.astype("d")
    n=len(x)
    if np.linalg.norm(z)==0:return 0.,0.,np.zeros(n),np.zeros_like(z)
    # Outer approximation to the norm ball. The separation oracle returns
    # the direction of any violating point, a valid new supporting plane.
    # LP marginals on the signed measurement inequalities give feasible
    # coefficients for the unconstrained uniform-risk minimization.
    constraints=[*x,*(-x)]
    bound=[*delta,*delta]
    best=L*np.linalg.norm(z)
    low=0.
    coef=np.zeros(n)
    direction=np.zeros_like(z)
    for j in range(rounds):
        lp=linprog(-z,np.stack(constraints),np.array(bound),bounds=[(-L,L)]*len(z),
                   method="highs")
        if not lp.success:raise ArithmeticError(lp.message)
        h=lp.x
        v=h/max(1.,np.linalg.norm(h)/L,np.max(abs(x@h)/delta))
        if v@z>low:direction,low=v,float(v@z)
        a=-lp.ineqlin.marginals
        c=a[:n]-a[n:2*n]
        hi=L*np.linalg.norm(z-x.T@c)+delta@abs(c)
        if hi<best:best,coef=hi,c
        assert low<=best+1.e-8
        if best-low<=1.e-7*max(1.,best):break
        if np.linalg.norm(h)<1.e-20:break
        constraints.append(h/np.linalg.norm(h))
        bound.append(L)
    return low,best,coef,direction
