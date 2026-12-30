"""Check that a failed absolute discrepancy can never certify another model."""
import numpy as np
from . import audit70 as au
from .book70 import READERS,ACTIONS,FIXED


def run():
    gen=np.random.default_rng(70489)
    n=36
    pred=gen.normal(size=(n,6,len(READERS),16))
    j=READERS.index("DropPair")
    pred[:,:,j]*=1.e16
    y=gen.normal(size=(n,16))
    a=gen.integers(0,6,size=(n,len(ACTIONS)))
    a[:,FIXED]=np.arange(6)
    fn=lambda k:pred[:,k]
    starts=np.arange(0,n,9)
    raw=au.direct(fn,y,a,starts,3,READERS,ACTIONS)
    test={k:v.copy()for k,v in raw.items()}
    z=test["grid"][:,j]
    z[:]=np.nextafter(z,np.inf)
    def check(panel="Scatter"):return au.verify(raw,test,panel,fn,y,a,3,starts)
    active=check()
    assert not active["original"]and active["scale_points"]==len(ACTIONS)
    assert active["points"]+active["scale_points"]==22477
    assert 0<active["gpu_rel"]<active["eps"]
    def fails(*args):
        try:check(*args)
        except ArithmeticError:return
        raise AssertionError("did not reject a disallowed change")
    fails("Geometry")
    test["grid"][1,0,0,0]+=1.
    fails()
    test["grid"][1,0,0,0]=raw["grid"][1,0,0,0]
    z[0,0,0]*=1.+1.e-10
    fails()
    test["grid"][:]=raw["grid"]
    assert check()["original"]==1
    print("Scale test passed. Retained original failure and blocked three perturbations.")


if __name__=="__main__":run()
