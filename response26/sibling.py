"""Projection onto observable corrections using exchanged training residuals.

The algebra operates on quartet rows only in the objective. A deployed model
never observes an exchange partner. The three matrices exchange sign,
width, and both factors. See DERIVATION.md for the estimand and limitations.
"""
import numpy as np
import torch
from torch import nn


def swaps():
    # Pi_1: +- flip; Pi_2: width flip; Pi_3: product.
    return np.stack([np.eye(4)[np.arange(4) ^ j] for j in (1,2,3)])


def exchange(weights=(.8,.15,.05)):
    w = np.array(weights, dtype=float)
    assert w.shape == (3,) and w.min() >= 0 and np.isclose(w.sum(),1.)
    return (w[:,None,None]*swaps()).sum(0)


def mix(v, matrix):
    # v is [families*draws*4, response dimensions].
    a = v.reshape(-1,4,v.shape[-1])
    return (matrix@a).reshape_as(v)


def split(v, matrix):
    return (v-mix(v,matrix))*.5


def bellman(base, change, y, matrix, rho, centered=True):
    # Detached Monte Carlo target for P of an exchange of the current
    # error, with a control variate for the irreducible within-start error.
    # Uncentered version assumes base is the conditional mean.
    e = base-y
    return rho*(mix(e+change,matrix) - (e if centered else 0.))


def advantage(base, change, target, matrix, rho):
    # Population expectation of the dot product of this defect with
    # any function of x vanishes at the two-stage fixed point.
    return change-bellman(base,change,target,matrix,rho)


def loss(error, core, ref, strip=.21, floor=.001, normalize=True):
    # Scale by E||reference||² per training family, not per sibling.
    # Used as an optimization preconditioner, never at inference.
    def energy(t):
        return t.reshape(3,-1,t.shape[-1]).square().mean((1,2))
    def score(e,y):
        num = energy(e)
        if normalize:
            return num / energy(y).clamp_min(floor)
        return num
    a = score(error.index_select(1,core),ref.index_select(1,core))
    b = score(error,ref)
    return (a+strip*b).mean()


def test_exact():
    # Finite, genuinely many-to-one observation map. This computes the
    # full population solution over functions of the observation, without
    # regression or regularization. Treat all quartet rows uniformly.
    rng = np.random.default_rng(6385964)
    for law in ((1.,0.,0.),(.8,.15,.05)):
        s = np.kron(np.eye(35), exchange(law))
        for dim in (3,8,55):
            labels = rng.integers(dim,size=len(s))
            k = np.unique(labels,return_inverse=True)[1]
            u = np.eye(k.max()+1)[k]
            p = (u/u.sum(0))@u.T
            h = np.eye(len(s))-s
            y = rng.normal(size=(len(s),7))
            m = p@y
            for r in (0., .25, .86, .95):
                a = r/(1-r)
                w = np.eye(len(s))+a*h
                f = u@np.linalg.solve(u.T@w@u,u.T@w@y)
                def risk(v):
                    z = v-y
                    return (z*(w@z)).sum()
                assert risk(f) <= risk(m)+1.e-8
                c = np.zeros_like(y)
                for j in range(720):
                    c = r*p@(s@(m+c-y)-(m-y))
                np.testing.assert_allclose(m+c,f,atol=2.e-11)
                np.testing.assert_allclose(p@(w@(f-y)),0.,atol=2.e-11)
                if r:
                    # Pareto trade-off, exact amount of ordinary risk lost.
                    np.testing.assert_allclose(((f-y)**2).sum()-((m-y)**2).sum(),
                                               (c*c).sum(),atol=2.e-10)
                t = [torch.as_tensor(z) for z in (m,c,y,exchange(law))]
                v = advantage(*t,r).numpy()
                np.testing.assert_allclose(p@v,0.,atol=2.e-11)
    print("finite population, normal equations, exchange contraction, trade-off passed")


if __name__ == "__main__":
    test_exact()
