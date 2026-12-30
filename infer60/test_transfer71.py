"""Test on artificial fields, with no target file from the lab."""
from collections import defaultdict
import torch
import numpy as np
from . import roles71 as p, report71 as out, statistics70 as st, test_score70 as fake
from .book70 import SLOTS, TICKS, FIXED, NAMES, READERS, ACTIONS


def mock_input():
    x=np.arange(5000,dtype="d")
    raw=np.broadcast_to(x,(304,75,len(x)))
    for s,g in p.PLANS:
        for xy in p.holes(raw):
            keys=p.capture(raw,xy,s,g)
            for k,v in keys.items():
                assert v.dtype==("d"if k=="answer"else"f")
            assert keys["answer"].shape==(len(p.END[s]),16)
            assert (keys["answer"]==s).all()
            k=keys["history"]
            assert len(k)==p.grid.prices("Cavity",g)["unique_history"]
            assert k.max()<keys["pilot"].min() and k.max()<keys["extra"].min()
    # Alter one answer at an interior point, holding observations fixed.
    x=np.zeros((304,75,5000),dtype="f")
    xy=p.holes(x)[1]
    for s,g in p.PLANS:
        a=p.capture(x,xy,s,g)
        i,j,_=p.grid.TARGET[-1]
        location=(xy[0]+i,xy[1]+j,p.END[s][-1]*s)
        x[location]=1.
        b=p.capture(x,xy,s,g)
        assert b["answer"][-1,-1]==1. and np.count_nonzero(b["answer"])==1
        for name in ("pilot","extra","history"):np.testing.assert_array_equal(a[name],b[name])
        x[location]=0.


def tests():
    torch.set_num_threads(1)
    torch.manual_seed(2128)
    mock_input()
    loc=[[j,k]for j in range(6)for k in range(j%3+1)]
    n=len(loc)
    r=fake.random(n,1,4)
    raw={k:np.stack([z for i in SLOTS])for k,z in r.items()}
    tables=defaultdict(list)
    for view in st.VIEWS+NAMES:
        out.compare(raw,dict(locations=loc),"time",1,14,view,tables)
    assert not tables["unavailable"]
    def find(v,p,k):
        z=[q for q in tables["effects"]if(q["view"],q["panel"],q["reference"])==(v,p,k)]
        assert len(z)==1
        return z[0]
    for v in st.VIEWS:
        for k in ("Envelope","Paired"):
            each=[find(v,r,k)for r in out.RUNS]
            for group,ids in out.SETS.items():
                q=find(v,group,k)
                for metric in ("center","rival","full","rival_full"):
                    assert np.isclose(q[metric],np.mean([each[j][metric]for j in ids]))
                other=find(v,group,"Single"if k=="Envelope"else"PairedSingle")
                assert q["rival"]<=other["rival"]+1.e-12
    for i,k in enumerate(NAMES):
        r1=find(k,"Mean","Envelope")
        r2=find("decision","Mean",ACTIONS[FIXED[i]])if ACTIONS[FIXED[i]] in st.subsets("decision")else None
        if r2 is not None:assert np.isclose(r1["center"],r2["rival"])
    for j,label in enumerate(out.RUNS):
        q=find("paid",label,"OldZero")
        assert np.isclose(q["rival"],1.) and np.isclose(q["rival_full"],1.)
        z=raw["grid"][0]
        ids=[k for k,v in enumerate(loc)if v[0]==j]
        baseline=z[ids,0,0].sum(0)/raw["target"][0,ids].sum(0)
        np.testing.assert_allclose(baseline,[q["center"],q["full"]])
    q0=out.assess(tables["effects"],[])[1]
    assert all(not r["passed"]for r in q0.values())
    missing=defaultdict(list)
    out.compare(raw,dict(locations=[(i if i!=5 else 4,k+(6 if i==5 else 0))for i,k in loc]),
                "fixed",1,14,"paid",missing)
    assert "Mean"in {x["panel"]for x in missing["unavailable"]}
    print("H71 passed",len(tables["effects"]),len(tables["ranks"]),len(tables["seeds"]))


if __name__=="__main__":tests()
