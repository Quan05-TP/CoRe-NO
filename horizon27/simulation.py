"""Rehearse complete report using generated arrays without score access."""
from pathlib import Path
import sys
import numpy as np
from . import score as S
A,G,V = S.A,S.G,S.V


def case():
    rng = np.random.default_rng(1809)
    y = rng.normal(size=(A.N,16))*.01
    y[528:1898] *= .0002
    hold = np.sqrt(G.region_power(y))
    analytic = rng.random((1,A.N,len(A.R.REF)))
    analytic[:,:,0] = hold[None,:,0]
    for b in A.P.CLOCKS:
        loss = np.sqrt(G.region_power(rng.normal(size=(8*A.N,16)))).reshape(8,A.N,5)
        loss *= hold[None,:,:]*.7
        p = rng.random((8,A.N,5,len(S.READERS)))
        p[:,:,:,3] = .5
        err = np.broadcast_to(hold[None,:,0:1],(8,A.N,len(A.ARMS))).copy()
        err[:,:,:S.HOLD] *= rng.random(err[:,:,:S.HOLD].shape)+.3
        err[:,:,0] = loss[:,:,0]
        err[:,:,S.HOLD:] = analytic
        v = rng.normal(size=(8,A.N,*V.W[:2]))
        yield b,(err,p,loss,hold,v)


def quick():
    from . import tests
    tests.check()
    # Column gathering can return F order. Zero predictions use C order.
    a = np.random.default_rng(10).normal(size=(A.N,160))
    t = np.ascontiguousarray(a[:,S.I.CORE])
    assert np.array_equal(G.rms(np.zeros(t.shape)-t),np.sqrt(G.region_power(t))[:,0])
    a = np.zeros((8,A.N,2))
    a[:,528:537,0] = 18
    a[:,537:540,0] = 2
    a[:,:,1] = np.arange(8)[:,None]
    draws = 173
    u = S.boot(a,"Hamburg",draws)
    assert np.allclose(u[:,0],10)
    for name in A.GROUPS:
        np.testing.assert_allclose(u[:,1],S.boot(a,name,draws)[:,1])
    t = next(case())[1]
    assert np.isfinite(t[0]).all()
    y = np.zeros((8,A.N,16))
    y[:,A.CUT["Periodic"]] = 1
    assert S.collapse(y,"Hamburg").sum()==0
    print("checks",A.SIZE,A.N,flush=True)


if __name__ == "__main__":
    quick()
    S.evaluate(case(),Path(sys.argv[1]),"1"*64,"2"*64,"3"*64,int(sys.argv[2]))
