"""Transfer only scheduled exterior series. Keep responses in a separate packet."""
import io,hashlib,json,zipfile
import numpy as np
from pathlib import Path
from design43 import records as R
from .geometry import LAYOUTS,points,CORE


def sites():
    return sorted(set().union(*[set(points(k))for k in LAYOUTS]))


def axes(w,key,lag):
    assert key in LAYOUTS and lag in (0,1,2)
    j=[sites().index(p)for p in points(key)]
    return w[:,2-lag:5-lag,j].reshape(len(w),75)


def pack(path,values):
    vals={}
    for k,x in values.items():
        assert np.isfinite(x).all()
        buf=io.BytesIO()
        np.save(buf,x,allow_pickle=False)
        vals[k+".npy"]=buf.getvalue()
    R.save(path,vals)
    return R.checksum(path)


def load(path,sha):
    assert R.checksum(path)==sha
    with zipfile.ZipFile(path)as z:
        return {Path(k).stem:np.load(io.BytesIO(z.read(k)),allow_pickle=False)for k in z.namelist()}


def subset(w,y,m):
    assert w.dtype==y.dtype==np.float32 and m.dtype==np.int32
    assert w.shape==(len(y),5,len(sites()))and y.shape==(len(m),16)and m.shape[1]==4
    assert all(np.isfinite(x).all()for x in (w,y,m))
    return w,y,m


def prepare(src,ext):
    from . import windows as W
    w,y,m=W.data(src,ext)
    x=w[:,2:, [W.ALL.index(p)for p in sites()]].astype("f")
    a,b,c=subset(x,y.astype("f"),m)
    for k in LAYOUTS:
        for j in range(3):
            assert np.array_equal(axes(x,k,j),W.schedule(w,k,j).reshape(len(w),75).astype("f"))
    for name,values in (("ArchiveInputs",dict(x=a)),("ArchiveLabels",dict(y=b,meta=c))):
        path=ext/(name+".zip")
        print(name,path.stat().st_size if path.exists() else 0,pack(path,values),path.stat().st_size,flush=True)
    print("sites",len(sites()),"windows",len(a))
