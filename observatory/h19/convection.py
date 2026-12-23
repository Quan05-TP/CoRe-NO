"""Curator-only thermal conditions. One pass per object, blind outputs separated."""
import json,sys,h5py
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from ..h15.ranges import request,sha,write,read,npfile
from ..h16 import dedalus
from ..h18 import volume
from . import fresh

FORCED=tuple(range(120,160))
def save(root,k,index,fields,**row):
    # fields [trajectories,15 consecutive times,20,20].
    a=fields[:,:13].copy()
    a[:,:,5:15,5:15]=0.
    d=np.diff(fields[:,-7:,5:15,5:15],axis=1)
    if not np.isfinite(fields).all()or a.shape[1:]!=(13,20,20):raise ValueError("field")
    folder=root/k
    x=folder/"cache"/f"{index}.npz"
    p=folder/"reference"/f"{index}.npz"
    npfile(x,x=a)
    npfile(p,delta=d)
    write(folder/"proof"/f"{index}.json",dict(index=index,n=len(fields),
                     input=sha(x.read_bytes()),response=sha(p.read_bytes()),**row))

def heating(root,curator,i):
    if (root/"Forced"/"proof"/f"{i}.json").exists():return
    ledger=dedalus.inventory(curator)
    rows=[]
    params=[]
    frames=[]
    gaps=[]
    q=dedalus.meta(curator,ledger,"train",i)
    for j,(m,t,data,tag,src)in enumerate(dedalus.readpart(ledger,"train",i,True)):
        if q[j]!=dict(p=m.tolist(),times=t.tolist(),pin=tag):raise ValueError("metadata")
        p=data["buoyancy_trajectory"]
        if p.shape!=(len(t),16384)or len(t)<29 or not np.all(np.diff(t)>0):raise ValueError(i)
        rows.append(dedalus.project(p[14:29],data["spatial_coordinates"]))
        params.append(sha(m.tobytes()))
        frames.append(sha(p[14:29].tobytes()))
        gaps.append(list(map(float,np.diff(t[14:29]))))
    if len(rows)!=5:raise ValueError(i)
    save(root,"Forced",i,np.stack(rows),drivers=params,frames=frames,gaps=gaps,archive=src,
         source=dedalus.path("train",i),revision=dedalus.REV)

def forcing(root,curator,prior,workers):
    history={d for p in [curator/"proof"/"train",curator/"proof"/"test",prior/"forced"/"proof"/"train"]for f
        in p.glob("therm*.json")for d in json.loads(f.read_bytes())["drivers"]}
    if len(history)!=440:raise ValueError(len(history))
    with ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(heating,root,curator,i):i for i in FORCED}
        for n,f in enumerate(as_completed(jobs)):
            f.result()
            print("forced",n+1,flush=True)
    p=root/"Forced"/"proof"
    t=[json.loads((p/f"{i}.json").read_bytes())for i in FORCED]
    u={x for r in t for x in r["drivers"]}
    if len(u)!=200 or u&history:raise ValueError("repeat forcing")
    write(root/"Forced"/"ledger.json",t)
    print("forcing conditions",len(u),len(history),"prior",flush=True)


def locations(root):
    p=root/"volume"/"later.json"
    if p.exists():return json.loads(p.read_bytes())
    d=[]
    with h5py.File(fresh.View(root),"r")as file:
        for e in range(20):
            x=file["states"+str(e)]
            if x.shape!=(1000,*volume.SHAPE)or x.chunks!=(1,*volume.SHAPE)or x.compression!="gzip":
                raise ValueError("layout")
            for t in range(volume.CUT-12,volume.CUT+3):
                rec=x.id.get_chunk_info_by_coord((t,0,0,0,0))
                if rec.filter_mask or rec.chunk_offset!=(t,0,0,0,0):raise ValueError("offset")
                d.append([e,t,rec.byte_offset,rec.size])
    write(p,d)
    return d

def piece(root,row):
    e,t,start,n=row
    f=root/"volume"/"staging"/f"{e}-{t}.npz"
    if not f.exists():
        z=request(fresh.V_URL,start,n,fresh.V_N)[0]
        b=volume.decode(z)
        npfile(f,p=volume.project(b[0]),tag=sha(z))
    return f


def volumes(root,workers):
    stamps=json.loads((root/"volume"/"starts.json").read_bytes())
    if len(stamps["disjoint"])!=20:raise ValueError("overlap with previous")
    d=locations(root)
    with ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(piece,root,v):v for v in d}
        for j,f in enumerate(as_completed(jobs)):
            f.result()
            if j%10==9:print("3D",j+1,flush=True)
    table=[]
    for e in range(20):
        rows=[v for v in d if v[0]==e]
        if [q[1]for q in rows]!=list(range(volume.CUT-12,volume.CUT+3)):raise ValueError(e)
        arrays=[read(piece(root,v))for v in rows]
        g=np.stack([a["p"]for a in arrays],axis=1)
        save(root,"Volume",e,g,start=stamps["validation"][e],frames=[
            v+[str(a["tag"])]for v,a in zip(rows,arrays)],source=fresh.V_URL)
        table.append(json.loads((root/"Volume"/"proof"/f"{e}.json").read_bytes()))
    write(root/"Volume"/"ledger.json",table)

if __name__=="__main__":
    if sys.argv[1]=="volume":volumes(Path(sys.argv[2]),int(sys.argv[3]))
    if sys.argv[1]=="forced":forcing(*map(Path,sys.argv[2:5]),int(sys.argv[5]))
