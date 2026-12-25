"""Verify the additional dry-convection archive using only fixed metadata."""
import numpy as np
from observatory.h15.ranges import sha
from aperture32.inventory import read,digest
from inverse29.sampling import SITES
from . import cbl


def entries(root):
    folder=root/"held"
    for h in cbl.LEVELS:
        header=None
        for t in cbl.STARTS:
            k=cbl.key(h,t)
            doc=read(folder/"index"/(k+".json"))
            names=[f"{k}_{i}_{j}_{w}"for i in range(4) for j in range(4) for w in (128,64)]
            assert doc["key"]==k and doc["n"]==32 and doc["ids"]==names
            assert np.array_equal(doc["times"],np.tile(np.arange(t,t+7),(32,1)))
            facts=doc["facts"]
            assert facts["group"]=="CBL" and facts["source"]==cbl.address(h)
            assert facts["channel"]==1 and facts["height"]==h and facts["start"]==t
            if header is None:header=facts["header"]
            assert header==facts["header"] and len(header)==64
            assert len(facts["extents"])==3
            for (a,b,c),(j,n)in zip(facts["extents"],((0,3),(3,2),(5,2))):
                assert (a,b)==(128+(1000+t+j)*cbl.STEP,n*cbl.STEP) and len(c)==64
            x=folder/"observed"/(k+".npz")
            y=folder/"sealed"/(k+".npz")
            assert sha(x.read_bytes())==doc["observed"] and sha(y.read_bytes())==doc["sealed"]
            yield names,["CBL"]*32,doc,x


def inventory(root):
    rows=list(entries(root))
    names=sum([n for n,g,d,x in rows],[])
    groups=sum([g for n,g,d,x in rows],[])
    assert len(set(groups))==1
    assert len(set(names))==len(names)==768 and len(rows)==24
    return dict(cases=len(names),groups=1,records=len(rows),order=digest([names,groups]),
                metadata=digest([d for n,g,d,x in rows]),addresses=digest(SITES.tolist()))


def inputs(root):
    for names,groups,doc,x in entries(root):
        with np.load(x,allow_pickle=False)as z:v=z["data"]
        assert v.dtype==np.float32 and v.shape==(32,333) and np.isfinite(v).all()
        yield names,groups,v
