"""Official held Wave-Layer and Wave-Gauss trajectories, with a new readout.

Get only the scalar solutions, without access to the wave-speed field.
The same physical sample interval is used throughout a given episode.
Maximum required lag 12. No fabricated values, extrapolation or padding.
"""
import sys,io,json
from pathlib import Path
import h5py
import numpy as np
from concurrent.futures import ThreadPoolExecutor,as_completed
from ..h15 import rbc
from ..h15.ranges import request,sha,write,read,npfile
from ident import panels

PDE={"Wave-Layer":("8610cab8855aef5fcd59b39da53b475fed603bab",21,4827215552),
     "Wave-Gauss":("d0eadc49f9a589e2b9bda7b0d51736ccf91cadd6",16,3677884160)}
START=3504-240
BASE="https://huggingface.co/datasets/camlab-ethz/"
BLOCK=128*128*4
def url(k):return BASE+k+"/resolve/"+PDE[k][0]+"/solution_2.nc"

class Table(rbc.Index):
    def __init__(self,root,k):
        self.folder=root/k/"index"
        self.url=url(k)
        self.size=PDE[k][2]
        self.pos=0
        self.calls=0
        self.page(0)
        self.chunks=[]
    def readinto(self,v):
        # Request a single uncompressed full tile via the logical API
        # to let HDF5 seek straight to the right leaf of the B-tree.
        # Record the offset only. No placeholder array is ever used.
        if len(v)==BLOCK and self.pos>131072:
            self.chunks.append(self.pos)
            v[:]=bytes(BLOCK)
            self.pos+=BLOCK
            return BLOCK
        return super().readinto(v)

def catalogue(root,k,interval=None):
    folder=root/k
    file=folder/"shard.json"
    if interval is None and file.exists():
        a=json.loads(file.read_bytes())
        if a["path"]!=url(k)or a["size"]!=PDE[k][2]:raise ValueError(k)
        return a["table"]
    store=Table(root,k)
    nt=PDE[k][1]
    rows={}
    with h5py.File(store,"r")as h:
        x=h["solution"]
        if x.shape!=(3504,nt,128,128)or x.chunks!=(1,1,128,128):raise ValueError("shape")
        if x.dtype.str!="<f4"or x.compression or x.shuffle or x.fletcher32:raise ValueError("format")
        for j in (interval if interval is not None else range(START,3504)):
            positions=[]
            for t in range(nt):
                store.chunks.clear()
                x[j,t,:,:]
                if len(store.chunks)!=1:raise ValueError("missing tile")
                positions.append(store.chunks[0])
            rows[str(j)]=positions
    print(k,len(rows),store.calls,"pages",flush=True)
    if interval is None:
        offsets=[o for r in rows.values()for o in r]
        if len(set(offsets))!=nt*240:raise ValueError("overlap")
        write(file,dict(path=url(k),size=store.size,table=rows))
    return rows

if __name__=="__main__"and sys.argv[1]=="plan":
    root=Path(sys.argv[2])
    def read_all(k):return catalogue(root,k)
    for x in ThreadPoolExecutor(2).map(read_all,PDE):print("indexed",len(x),flush=True)


def runs(locations):
    ordered=sorted((offset,j)for j,offset in enumerate(locations))
    groups=[]
    for start,j in ordered:
        if not groups or start!=groups[-1][0]+BLOCK*len(groups[-1][1]):groups.append([start,[]])
        groups[-1][1].append(j)
    return groups

def sample(root,k,idx):
    folder=root/k
    log=folder/"proof"/f"{idx}.json"
    if log.exists():return
    arrays=[]
    table=catalogue(root,k)
    offsets=table[str(idx)]
    a=np.zeros((len(offsets),128,128),"<f4")
    for start,indices in runs(offsets):
        v=request(url(k),start,BLOCK*len(indices),PDE[k][2])[0]
        a[indices]=np.frombuffer(v,dtype="<f4").reshape(len(indices),128,128)
        arrays.append([start,len(indices),sha(v)])
    if not np.isfinite(a).all():raise ValueError("finite")
    last=len(a)-3
    grid=panels.coarsen(a).astype("f4")
    v=grid[last-12:last+1].copy()
    v[:,5:15,5:15]=0.
    y=grid[-7:,5:15,5:15]
    history=folder/"cache"/f"{idx}.npz"
    target=folder/"reference"/f"{idx}.npz"
    npfile(history,x=v)
    npfile(target,delta=np.diff(y,axis=0))
    write(log,dict(global_id=idx+7008,frame=last,parts=arrays,initial=sha(a[0].tobytes()),
        input=sha(history.read_bytes()),response=sha(target.read_bytes())))


def collect(root,workers):
    recent={}
    for k in PDE:
        d=catalogue(root,k)
        if len(d)!=240:raise ValueError(k)
    with ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(sample,root,k,i):(k,i)for i in range(START,3504)for k in PDE}
        failures=[]
        for j,f in enumerate(as_completed(jobs)):
            try:f.result()
            except Exception as exc:
                failures.append(jobs[f])
                print(jobs[f],str(exc)[:144],flush=True)
            if j%32==31:print("read",j+1,len(failures),flush=True)
        if failures:raise ValueError(len(failures))
    for k in PDE:
        rows=[json.loads((root/k/"proof"/f"{i}.json").read_bytes())for i in range(START,3504)]
        recent[k]=set(r["initial"]for r in rows)
        if len(recent[k])!=240:raise ValueError("same initial")
        write(root/k/"ledger.json",rows)
    print("shared starts between files",len(set.intersection(*recent.values())),flush=True)

if __name__=="__main__"and sys.argv[1]=="collect":collect(Path(sys.argv[2]),int(sys.argv[3]))


def audit(root,k):
    # Compare every recorded address to the independent HDF5 raw key
    # table for the last shard. Parse only known little-endian v1
    # 4D leaves with the stored element extent. Fall closed.
    import struct
    d=catalogue(root,k)
    leaves={}
    for f in sorted((root/k/"index").glob("*.npz")):
        a=read(f)
        b=a["b"].tobytes()
        if str(a["url"])!=url(k)or int(a["size"])!=PDE[k][2]or sha(b)!=str(a["sha"]):raise ValueError(k)
        if b[:6]!=b"TREE\x01\x00":continue
        for i in range(int.from_bytes(b[6:8],"little")):
            n,flag,j,t,x,y,z,address=struct.unpack_from("<II5QQ",b,24+56*i)
            if n!=BLOCK or flag or x or y or z:raise ValueError((f,i))
            leaves[j,t]=address
    for j in range(START,3504):
        if len(d[str(j)])!=PDE[k][1]:raise ValueError(j)
        for t,o in enumerate(d[str(j)]):
            if leaves[j,t]!=o or o+BLOCK>PDE[k][2]:raise ValueError((j,t,o))
    print(k,"index check",len(d)*PDE[k][1],"tiles",sum(len(runs(t))for t in d.values()),"reads")

if __name__=="__main__"and sys.argv[1]=="audit":
    for key in PDE:audit(Path(sys.argv[2]),key)
