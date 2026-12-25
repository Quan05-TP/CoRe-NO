"""Metadata and byte checks for the two acoustics additions."""
import numpy as np
from observatory.h15.ranges import sha
from reach33 import rooms as R
from aperture32.inventory import read,digest


def entries(root,panel):
    assert panel in ("Room","Mesh")
    folder=root/"rooms"
    for i in range(32 if panel=="Room"else 1):
        key=f"Room{i:03}"if panel=="Room"else panel
        meta=read(folder/"index"/(key+".json"))
        assert meta["key"]==key
        f=meta["facts"]
        if key=="Mesh":
            assert f["source"]==R.ZIP
            assert len(set(f["idsRaw"]))==108 and len(f["digests"])==108
            assert len(set(q[-1]for q in f["digests"]))==108
            cut=np.tile(R.MESH,(32,1))
        else:
            assert f["source"]==R.BASE+f"room_{i:03}.hdf5/content"
            assert f["idx"]==1000+i
            assert len(f["digests"])==len(np.unique(R.I))
            for j,(off,n,h) in zip(np.unique(R.I),f["digests"]):
                z=R.J[R.I==j]
                assert int(off)==R.H+((11*22+j+1)*22+1+int(z.min()))*96000
                assert int(n)==(1+int(np.ptp(z)))*96000 and len(h)==64
            cut=np.array(f["center"])[:,None]+np.arange(12,193,12)
            assert cut.shape==(5,16)
        times,names=R.table(key,panel,cut)
        assert np.array_equal(times.reshape(-1,7),meta["times"])
        assert meta["ids"]==names and len(names)==meta["n"] and f["group"]==key
        x=folder/"observed"/(key+".npz")
        y=folder/"sealed"/(key+".npz")
        assert sha(x.read_bytes())==meta["observed"] and sha(y.read_bytes())==meta["sealed"]
        yield names,[key]*len(names),meta,x


def inventory(root,panel):
    rows=list(entries(root,panel))
    names=sum([n for n,g,d,x in rows],[])
    groups=sum([g for n,g,d,x in rows],[])
    assert len(set(names))==len(names)==(5120 if panel=="Room"else 3072)
    assert len(set(groups))==len(rows)
    return dict(cases=len(names),groups=len(rows),order=digest([names,groups]),
             metadata=digest([d for n,g,d,x in rows]),addresses=digest(R.S.SITES.tolist()))


def inputs(root,panel):
    for names,groups,doc,x in entries(root,panel):
        with np.load(x,allow_pickle=False)as z:v=z["data"]
        assert v.dtype==np.float32 and v.shape==(len(names),333) and np.isfinite(v).all()
        yield names,groups,v
