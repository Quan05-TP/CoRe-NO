"""One predetermined y,z slice. Check HDF5 metadata and cache only 64 KiB planes."""
from pathlib import Path
import io
import sys
import hashlib

import numpy as np
import h5py

from observatory.h15.ranges import request,sha,read,npfile
from observatory.h19.convection import save
from observatory.h20.collect import parallel
from ident.panels import coarsen
from .collect import MIX

REVISION = "076f4327d853be604c83b17132e185aaf971ecbe"
URL = ("https://huggingface.co/datasets/pmukhop/rti-dataset-boussinesq/resolve/"
       + REVISION + "/data/{}/normSetV2-256_256norm.h5")
CUTS = (23,38,53,68,83,98)
TIMES = (0,*range(11,101))
B = 128*128*4
X = 64
OFFSET = 14120
HEAD = 131072


class Reader(io.RawIOBase):
    """Read h5py metadata from the exact two pages containing it."""
    def __init__(self,part):
        self.url=URL.format(part)
        self.size=10167018712 if part=="train" else 3389023448
        places=(0,self.size-HEAD)
        self.pages={j:request(self.url,j,HEAD,self.size)[0] for j in places}
        self.pos=0

    def seek(self,offset,way=0):
        self.pos=offset+(0,self.pos,self.size)[way]
        return self.pos

    def tell(self):return self.pos

    def readinto(self,view):
        n=len(view)
        start=self.pos
        for k,value in self.pages.items():
            if k<=start and start+n<=k+len(value):
                view[:]=value[start-k:start-k+n]
                self.pos+=n
                return n
        raise ValueError("unverified metadata location")


def audit(part):
    r=Reader(part)
    with h5py.File(r,"r") as f:
        count=sum(k==part for k,j in MIX)
        a=f["t0_fields/density"]
        d=f["dimensions"]
        if (a.shape!=(count,101,128,128,128) or a.dtype.str!="<f4" or
            a.chunks is not None or a.compression or a.id.get_offset()!=OFFSET or
            list(d.attrs["spatial_dims"])!=["x","y","z"] or
            int(f.attrs["n_trajectories"])!=count):raise ValueError("RTI metadata")
        for k in ("x","y","z","time"):
            np.testing.assert_array_equal(d[k][:],np.arange(101 if k=="time" else 128))
        for k in ("x","y"):
            if k+"_periodic" not in f["boundary_conditions"]:raise ValueError("axes")
    return dict(url=r.url,size=r.size,header=[sha(v)for v in r.pages.values()])


def offset(j,t):
    if not 0<=j<3 or not 0<=t<=100:raise ValueError("index")
    return OFFSET+B*((j*101+t)*128+X)


def plane(f,meta,j,t):
    start=offset(j,t)
    if not f.exists():
        v=request(meta["url"],start,B,meta["size"])[0]
        a=np.frombuffer(v,"<f4").reshape(128,128)
        npfile(f,field=a,sha=sha(v),byte=start,url=meta["url"])
    item=read(f)
    a=item["field"]
    if (str(item["url"])!=meta["url"] or int(item["byte"])!=start or a.shape!=(128,128)
        or a.dtype.str!="<f4" or not np.isfinite(a).all() or sha(a.tobytes())!=str(item["sha"])):
        raise ValueError("slice")
    return a,str(item["sha"])


def project(x):
    if x.shape!=(90,128,128) or not np.isfinite(x).all():raise ValueError("windows")
    out=coarsen(x).astype("<f4").reshape(6,15,20,20)
    for j,t in enumerate(CUTS):
        if TIMES[1+j*15+12]!=t:raise ValueError("alignment")
    return out


def acquire(root,workers):
    entries={k:audit(k)for k in ("train","valid","test")}
    print("verified RTI headers",flush=True)
    def one(pair):
        i,t=pair
        part,j=MIX[i]
        return plane(root/"slices"/f"{i}"/f"{t:03d}.npz",entries[part],j,t)
    pairs=[(i,t)for i in range(len(MIX)) for t in TIMES]
    parallel(pairs,one,workers)
    starts=set()
    for i,(part,j)in enumerate(MIX):
        a,d=zip(*(one((i,t)) for t in TIMES))
        x=np.stack(a)
        if d[0] in starts:raise ValueError("overlapping starts")
        starts.add(d[0])
        if len(set(d))!=len(d):raise ValueError("repeated slice")
        # Monitor orientation using only the initial face values.
        v=x[0].astype(float)
        gradient=np.array([abs(v[:8,:].mean()-v[-8:,:].mean()),
                           abs(v[:,:8].mean()-v[:,-8:].mean())])
        if gradient[1]<=5.*gradient[0]:raise ValueError("vertical orientation")
        fields=project(x[1:])
        save(root,"Mixing",i,fields,key=[part,j],source=entries[part],
             start=d[0],frames=list(d),cuts=CUTS,axis=0,location=X,
             orientation=gradient.tolist())
        print(i,"saved",len(fields),flush=True)


if __name__=="__main__":acquire(Path(sys.argv[1]),int(sys.argv[2]))
