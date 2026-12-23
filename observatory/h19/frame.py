"""Historical sampling calibration from the first shard (training only).

Do not infer a PDE time step or wave speed directly from the readme.
Check the observed spatial and temporal scales on public training draws.
The curator stores the solution field only for the first 128 draws,
separate from the two official evaluation portions in shard 2.
"""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np
from . import pdegym as P
from ..h15.ranges import read,sha,request,npfile,write
from ident import panels

class Table(P.Table):
    def __init__(self,root,key):
        self.folder=root/key/"index_train"
        self.url=P.url(key).replace("solution_2","solution_0")
        self.size=P.PDE[key][2]
        self.pos=self.calls=0
        self.chunks=[]
        self.page(0)
    def readinto(self,v):
        if len(v)==P.BLOCK:
            self.chunks.append(self.pos)
            v[:]=bytes(P.BLOCK)
            self.pos+=P.BLOCK
            return P.BLOCK
        return super().readinto(v)

def points(root,k,start=0,n=128):
    a=Table(root,k)
    out=[]
    with h5py.File(a,"r")as h:
        ds=h["solution"]
        if ds.shape!=(3504,P.PDE[k][1],128,128)or ds.dtype.str!="<f4":raise ValueError("shape")
        for t in range(start,start+n):
            a.chunks.clear()
            for j in range(ds.shape[1]):ds[t,j,:,:]
            if len(a.chunks)!=ds.shape[1]:raise ValueError("tiles")
            out.append((t,a.url,a.size,a.chunks.copy()))
    if len({x for _,_,_,r in out for x in r})!=ds_count(k,n):raise ValueError("collision")
    return out
def ds_count(k,n):return P.PDE[k][1]*n

def draw(root,k,p):
    j,url,n,offsets=p
    f=root/k/"training"/f"{j}.npz"
    if not f.exists():
        a=np.zeros((len(offsets),128,128),"<f4")
        for start,ix in P.runs(offsets):
            buf=request(url,start,P.BLOCK*len(ix),n)[0]
            a[ix]=np.frombuffer(buf,dtype="<f4").reshape(len(ix),128,128)
        if not np.isfinite(a).all():raise ValueError(j)
        npfile(f,scalar=panels.coarsen(a).astype("f4"),initial=sha(a[0].tobytes()),
               source=sha(a.tobytes()))
    return f
def collect(root,workers,n):
    for k in P.PDE:
        held={q["initial"]for key in P.PDE for q in P.json.loads((root/key/"ledger.json").read_bytes())}
        with ThreadPoolExecutor(workers)as pool:
            rows=[]
            for f in pool.map(lambda p:draw(root,k,p),points(root,k,n=n)):
                d=read(f)
                if str(d["initial"])in held:raise ValueError("used test start")
                rows.append(dict(name=f.name,source=str(d["source"]),cache=sha(f.read_bytes())))
                if len(rows)%16==0:print(k,len(rows),flush=True)
            write(root/k/f"training_{n}.json",rows)

if __name__=="__main__":collect(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
