"""Exact aliasing at all times for the actual 15-site geometry.

These examples live on the plane, or on a periodic domain of period 6.
They are not counterexamples with the exact dataset boundary conditions.
"""
import json
from math import gcd
from functools import reduce
import numpy as np
from evolve import panel


def lattice(s):
    v=s-s[0]
    minors=np.outer(v[:,0],v[:,1])-np.outer(v[:,1],v[:,0])
    return reduce(gcd,map(int,np.abs(minors).ravel()))


def spatial(s):
    k=np.pi/3
    g=k*(s.sum(1)-8)
    return np.stack((np.cos(g),np.sin(g)),1)


def twins(s,t,kind):
    # Wave equation u_tt=c^2 Delta u with c=1/sqrt(2).
    # Heat equation u_t + v.grad u = .05 Delta u with v=(1,-1).
    # The drift in this first thermal example is orthogonal to the wavevector.
    co,si=spatial(s).T
    time=np.asarray(t)[:,None]
    k=np.pi/3
    if kind=="wave":
        base=np.cos(time*k)*co
        gap=np.sin(time*k)*si
    elif kind=="diffusion":
        amp=np.exp(-.05*2*k*k*time)
        base=amp*co
        gap=amp*si
    elif kind=="advection":
        # Constant x-directed transport. Opposite longitudinal waves with
        # common temporal phase on the sensor lattice, in different flows.
        amp=np.exp(-.05*2*k*k*time)
        base=amp*np.cos(time*k)*co
        gap=amp*np.sin(time*k)*si
    else:
        raise ValueError(kind)
    return np.stack([base+gap,base-gap])


def summary():
    obs=np.argwhere(panel.MASK)
    shifted=obs.copy()
    shifted[np.all(obs==[4,4],axis=1)]=[4,5]
    core=np.indices((4,4)).reshape(2,-1).T+8
    assert len(obs)==len(np.unique(shifted,axis=0))==15
    assert np.all(obs.sum(1)%3==2)
    out=dict(lattice_index=[lattice(obs),lattice(shifted)],
             design_rank=[int(np.linalg.matrix_rank(spatial(x))) for x in (obs,shifted)],
             blind_center_cells=int((core.sum(1)%3!=2).sum()))
    for kind in ("wave","diffusion","advection"):
        history=twins(obs,range(5),kind)
        np.testing.assert_allclose(*history,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(*twins(obs,np.arange(-4,7,.0625),kind),atol=1.e-12)
        revealed=twins(shifted,range(5),kind)
        d=np.diff(twins(core,[5,6],kind),axis=1)
        # Data from the shifted array allow recovery in this two-mode model.
        coef=revealed@np.linalg.pinv(spatial(shifted)).T
        restored=coef@spatial(core).T
        np.testing.assert_allclose(restored,twins(core,range(5),kind),atol=1.e-12)
        out[kind]=dict(observed_max_gap=float(np.abs(history[0]-history[1]).max()),
              shifted_observed_max_gap=float(np.abs(revealed[0]-revealed[1]).max()),
              center_minimax_rmse=float(np.sqrt(np.mean((d[0]-d[1])**2))/2))
    return out


if __name__=="__main__":
    print(json.dumps(summary(),indent=2))
