"""Collect a disjoint acquisition replication on fixed, previously unused starts.

This local curator produces an array of permitted readings and a private
answer bank. The training branch cannot access that bank. A disjoint
training split can instead be gathered by a separate driver.
"""
import json,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import h5py
import numpy as np
from ..h15 import rbc
from ..h15.ranges import read,sha,write,request,npfile
from ..h19 import pdegym as P,convection as R
from ..h18 import volume
from ..h16 import dedalus

U0,U1=P.START-60,P.START
SETTINGS=tuple(range(92,116))
VOLUME=tuple(range(24))
URL=rbc.REPO+"/3D/train/ra2500.h5"
LENGTH=80076042578

def parallel(tasks,handler,n):
    bad=[]
    with ThreadPoolExecutor(n)as pool:
        work={pool.submit(handler,q):q for q in tasks}
        for i,f in enumerate(as_completed(work)):
            try:f.result()
            except Exception as e:
                print(str(work[f])[:80],type(e).__name__,str(e)[:180],flush=True)
                bad.append(work[f])
            if i%16==15 or i+1==len(tasks):print("finished",i+1,"errors",len(bad),flush=True)
    if bad:raise RuntimeError(len(bad))

def index(root,k):
    pos=root/k/"shard.json"
    if not pos.exists():
        table=P.catalogue(root,k,range(U0,U1))
        write(pos,dict(path=P.url(k),size=P.PDE[k][2],table=table))
    table=P.catalogue(root,k)
    if list(sorted(map(int,table)))!=list(range(U0,U1)):raise ValueError("wave selection")
    if len(set(o for t in table.values()for o in t))!=(U1-U0)*P.PDE[k][1]:raise ValueError("offsets")


def waves(root,n):
    for k in P.PDE:
        index(root,k)
        parallel(list(range(U0,U1)),lambda i:P.sample(root,k,i),n)


def thermal(root,dev,n):
    parallel(SETTINGS,lambda i:R.heating(root,dev,i),n)


class Cube(rbc.Index):
    def __init__(self,root):
        self.folder=root/"Volume"/"index"
        self.url,self.size=URL,LENGTH
        self.pos=self.calls=0
        self.page(0)


def locations(root,items):
    ptr=root/"Volume"/"locations"/(str(items[0])+"-"+str(items[-1])+".json")
    if ptr.exists():return json.loads(ptr.read_bytes())
    rows=[]
    with h5py.File(Cube(root),"r")as bank:
        for i in items:
            x=bank["states"+str(i)]
            if x.shape!=(1000,*volume.SHAPE)or x.chunks!=(1,*volume.SHAPE)or x.compression!="gzip":
                raise ValueError((i,x.shape,x.chunks))
            if x.dtype.str!="<f4"or x.shuffle or x.fletcher32:raise ValueError(i)
            for t in [0,*range(volume.CUT-12,volume.CUT+3)]:
                h=x.id.get_chunk_info_by_coord((t,0,0,0,0))
                if h.filter_mask or h.chunk_offset!=(t,0,0,0,0):raise ValueError("codec")
                rows.append([i,t,h.byte_offset,h.size])
    if len({q[2]for q in rows})!=len(items)*16:raise ValueError("tile")
    write(ptr,rows)
    return rows

def piece(root,row):
    i,t,at,m=row
    f=root/"Volume"/"tiles"/f"{i}-{t}.npz"
    if not f.exists():
        data=request(URL,at,m,LENGTH)[0]
        a=volume.decode(data)[0]
        if t==0:npfile(f,start=sha(a.tobytes()),pin=sha(data))
        else:npfile(f,value=volume.project(a),pin=sha(data))
    return f

def cubes(root,n):
    rows=locations(root,VOLUME)
    parallel(rows,lambda q:piece(root,q),n)
    for i in VOLUME:
        group=[q for q in rows if q[0]==i]
        if [q[1]for q in group]!=[0,*range(volume.CUT-12,volume.CUT+3)]:raise ValueError("cutoff")
        obj=[read(piece(root,q))for q in group]
        a=np.stack([q["value"]for q in obj[1:]],1)
        R.save(root,"Volume",i,a,start=str(obj[0]["start"]),source=URL,
               frames=[k+[str(q["pin"])]for k,q in zip(group,obj)])


def roster():
    for k in P.PDE:
        for i in range(U0,U1):yield k,i,1
    for i in SETTINGS:yield "Forced",i,5
    for i in VOLUME:yield "Volume",i,8


def audit(root,h19,h16,h18):
    names=[set()for _ in range(3)]
    used=[set()for _ in range(3)]
    for k in P.PDE:
        for f in (h19/k/"proof").glob("*.json"):used[0].add(json.loads(f.read_bytes())["initial"])
        for f in (h19/k/"training").glob("*.npz"):used[0].add(str(read(f)["initial"]))
    for path in (h16/"proof"/"train",h16/"proof"/"test",h18/"forced"/"proof",h19/"Forced"/"proof"):
        for f in path.rglob("*.json"):used[1].update(json.loads(f.read_bytes())["drivers"])
    for m in (h18,h19):
        for f in (m/("volume"if (m/"volume").exists()else "Volume")/"proof").glob("*.json"):used[2].add(json.loads(f.read_bytes())["start"])
    if list(map(len,used))!=[736,640,40]:raise ValueError("history counts")
    entries=[]
    for key,i,n in roster():
        g=root/key
        p=json.loads((g/"proof"/f"{i}.json").read_bytes())
        if key in P.PDE:names[0].add(p["initial"])
        elif key=="Volume":names[2].add(p["start"])
        else:names[1].update(p["drivers"])
        source=g/"cache"/f"{i}.npz"
        if sha(source.read_bytes())!=p["input"]or sha((g/"reference"/f"{i}.npz").read_bytes())!=p["response"]:
            raise ValueError("pin")
        x=read(source)["x"].reshape(n,13,20,20)
        if x[:,:,5:15,5:15].any()or not np.isfinite(x).all():raise ValueError("exterior")
        entries.append(dict(key=key,index=i,n=n,proof=p))
    if list(map(len,names))!=[120,120,24]or any(a&b for a,b in zip(names,used)):
        raise ValueError("overlap")
    f=root/"cohort.json"
    write(f,dict(entries=entries,count=list(map(len,names)),history=list(map(len,used))))
    print("no overlap",sum(t["n"]for t in entries),sha(f.read_bytes()))

if __name__=="__main__":
    r=Path(sys.argv[1])
    name=sys.argv[2]
    if name=="waves":waves(r,int(sys.argv[3]))
    if name=="thermal":thermal(r,Path(sys.argv[3]),int(sys.argv[4]))
    if name=="volume":cubes(r,int(sys.argv[3]))
    if name=="audit":audit(r,*map(Path,sys.argv[3:6]))
