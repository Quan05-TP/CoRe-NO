"""Exact innovation updates for two successive observations at the same sites."""
from functools import lru_cache
import numpy as np
from subspace.modes import inputs,outputs
from latent.bank import _condition


def gain(k, target, n):
    # GLS contributes to a level, but cancels for a difference functional.
    g,p,_ = _condition(k[:n,:n], k[:n]@target)
    contrast=target.sum(0)==0.
    g[:,contrast]=p@(k[:n]@target[:,contrast])
    return g


def parts(k):
    # The same target functionals are used for ALL prefix lengths.
    out=np.hstack(outputs(275,np.arange(75,275)))
    p3=gain(k,out,45)
    p4=gain(k,out,60)
    _,prec,det=_condition(k[:75,:75],k[:75]@out)
    p5=gain(k,out,75)
    # Each row of the last 15 rows is one physical site's signed response path.
    l4=gain(k,np.eye(275)[:,45:60],45)
    l5=gain(k,np.eye(275)[:,60:75],60)
    residual=np.eye(75)[:,45:].copy()
    residual[:45,:15]-=l4
    residual[:60,15:]-=l5
    first=np.pad(p3,((0,30),(0,0)))
    path=np.vstack([p4[-15:],p5[-15:]])
    if not np.allclose(first+residual@path,p5,atol=5.e-8,rtol=2.e-7):
        raise ValueError("Schur identity")
    # Expected marginal residual variances with an unknown constant mean.
    var=np.diag(residual.T@k[:75,:75]@residual).clip(1.e-12)
    return p5,prec,det,residual,path,var


@lru_cache(1)
def bank():
    return tuple(np.stack(group) for group in zip(*(parts(k) for k in inputs())))
