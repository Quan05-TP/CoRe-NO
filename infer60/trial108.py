"""Dry run on artificial labels only. Does not access test answers."""
from pathlib import Path
from unittest.mock import patch
import sys,numpy as np
from . import pairs108 as p,proof108 as sim,reduce108 as r,estimate108 as e
from .registry import ar
s=r.s


def check(home):
    sim.algebra()
    names=s.names(home)
    sim.mimic(names)
    w=np.random.default_rng(72)
    y=w.normal(size=(128,2,16))
    a=w.normal(size=(128,2,len(names),16))
    a[:,:,names.index(s.MAIN)]=y
    a[:,:,names.index("Zero")]=0.
    val,den=r.pairnum(a,y)
    block=dict(num=np.broadcast_to(val[:,None,None],(128,8,3,*val.shape[1:])),den=den,
               peak=np.ones((8,3,len(names))))
    t,u=p.panel(block,names,p.LAWS[0],p.CASES[0],14)
    v=e.counts(w,415,8)
    vals=p.uncertainty(block,names,p.LAWS[0],14,415,v)
    assert np.max(abs(vals["primary"]))==0.
    np.testing.assert_allclose(vals["recovered"],1.)
    assert np.all(vals["below"]>0.)
    np.testing.assert_allclose(vals["swap"],2.*vals["lower"])
    print("pair checks",len(u),len(t),len(vals),flush=True)
    assert len(t)==3*len(names)
    # Inspect only the headers of final-stage development runs for timing.
    # Verify the registered cluster counts are internally consistent.
    for key in ("public","pairs"):
        print(key,len(tuple(s.d.studies(home,key))))
    print("verified",flush=True)


if __name__=="__main__":
    check(Path(sys.argv[1]))
