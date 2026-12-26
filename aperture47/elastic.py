"""Download the cited displacement data directly on the compute filesystem."""
from pathlib import Path
import sys,hashlib
import numpy as np
import requests
from design43 import records as R
from interval46 import acquire as A,cases as C,geometry as G

N=593302880
SRC={"Single":"ba7a4363e22d7292c2dccbce1377376a","Diffuse":"3d763dcfcd258ce14273eaf43c43fe16"}
SITE=C.sites()+G.CORE
X,Y=np.asarray(SITE).T


def acquire(home,src):
    root=home/"fields47"
    root.mkdir(exist_ok=True)
    path=root/(src+".mat")
    key="000001" if src=="Single"else "030000"
    u=A.BASE+"14800925/files/Deltaevent_"+key+".mat/content"
    with requests.Session()as s:
        A.get(s,u,0,N,path,N)
    h=hashlib.md5()
    with path.open("rb")as stream:
        for b in iter(lambda:stream.read(1048576),b""):h.update(b)
    assert path.stat().st_size==N and h.hexdigest()==SRC[src]
    d=dict(key=src,md5=SRC[src],sha=R.checksum(path),url=u)
    R.put(path.with_suffix(".json"),R.encode(d))
    print("verified",src,d["sha"],flush=True)
    return path,d


def windows(path):
    from scipy.io import loadmat
    a=loadmat(path,variable_names=["vz_vx","dt","dx","dz"])
    assert abs(a["dt"].item()-.00025)<1.e-11
    np.testing.assert_allclose(a["dx"],.1/299.)
    np.testing.assert_allclose(a["dz"],.1/2399.)
    w=a["vz_vx"]
    assert w.shape==(300,2400,2,101)and w.dtype==np.float32
    for i in (0,1):
        for x in (60,150,240):
            for z in (480,1200,1920):
                for step in (1,2,4):
                    p=x+step*(X-10)
                    q=z+8*step*(Y-10)
                    for gap in (1,3):
                        time=np.arange(16,101,4)[:,None]+gap*np.arange(-4,1)
                        v=w[p,q,i,:].T[time]
                        assert v.shape==(22,5,len(SITE))and np.isfinite(v).all()
                        yield [i,z,step,gap],v


def prepare(home,key):
    file,d=acquire(home,key)
    blocks,rows=[],[]
    for row,w in windows(file):
        blocks.append(w)
        rows.extend([row]*len(w))
    a=np.concatenate(blocks)
    assert len(a)==2376
    x=a[:,:,:-16]
    y=a[:,-1,-16:]-a[:,-2,-16:]
    m=np.asarray(rows,dtype=np.int32)
    C.subset(x,y,m)
    info=dict(inputs=C.pack(home/(key+"Inputs.zip"),dict(x=x)),rows=len(x),
        labels=C.pack(home/(key+"Labels.zip"),dict(y=y,meta=m)),archive=key,index=d)
    R.put(home/(key+"Fields.json"),R.encode(info))
    print("prepared",key,R.pin(info),flush=True)


if __name__=="__main__":
    for src in sys.argv[2:]:
        assert src in SRC
        prepare(Path(sys.argv[1]).resolve(),src)
