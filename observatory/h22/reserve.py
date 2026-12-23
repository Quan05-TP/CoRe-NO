"""Curator-only untouched starts. Each record is either released once or stays locked."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from ..h15.ranges import sha,npfile,write,read
from ..h19 import pdegym as P,convection as F
from ..h20 import collect as H,stream as S
from . import bank as B

WAVES=tuple(range(H.U0-240,H.U0))
HEAT=tuple(range(44,92))
VOL=tuple(range(24,50))
ORDER=731051
N=2*len(WAVES)+5*len(HEAT)+8*len(VOL)

def roster():
    for k in P.PDE:
        for i in WAVES:yield k,i,1
    for i in HEAT:yield "Forced",i,5
    for i in VOL:yield "Volume",i,8

def waves(root,n):
    for k in P.PDE:
        f=root/k/"shard.json"
        if not f.exists():
            addresses=P.catalogue(root,k,WAVES)
            write(f,dict(path=P.url(k),size=P.PDE[k][2],table=addresses))
        addresses=P.catalogue(root,k)
        if sorted(map(int,addresses))!=list(WAVES):raise ValueError(k)
        if len(set(x for q in addresses.values()for x in q))!=len(WAVES)*P.PDE[k][1]:
            raise ValueError("repeated offset")
        H.parallel(WAVES,lambda i:P.sample(root,k,i),n)

def forced(root,prior,n):
    H.parallel(HEAT,lambda i:F.heating(root,prior/"h16",i),n)

def volume(root,n):
    rows=H.locations(root,VOL)
    H.parallel(rows,lambda v:H.piece(root,v),n)
    for i in VOL:
        group=[v for v in rows if v[0]==i]
        if [t[1] for t in group]!=[0,*range(H.volume.CUT-12,H.volume.CUT+3)]:
            raise ValueError("times")
        views=[read(H.piece(root,v))for v in group]
        x=np.stack([v["value"]for v in views[1:]],1)
        F.save(root,"Volume",i,x,start=str(views[0]["start"]),source=H.URL,
               frames=[v+[str(q["pin"])]for v,q in zip(group,views)])

def doc(path):
    return json.loads(path.read_bytes())

def history(prior):
    seen=[set(),set(),set()]
    # Prior H18/H19/H20 identities only. Do not open response arrays.
    s,drivers,temp=seen
    for k in P.PDE:
        for p in (prior/"h19"/k/"training").glob("*.npz"):
            with np.load(p)as a:s.add(str(a["initial"]))
        for stage in ("h19","h20"):
            for p in (prior/stage/k/"proof").glob("*.json"):s.add(doc(p)["initial"])
    for y in [(prior/"h16"/"proof"/k)for k in ("train","test")]+[
              prior/m/g/"proof"for m,g in (("h18","forced"),("h19","Forced"),("h20","Forced"))]:
        for p in y.rglob("*.json"):drivers.update(doc(p)["drivers"])
    for m in ("h18","h19","h20"):
        root=prior/m
        folder="volume"if (root/"volume").exists()else "Volume"
        for p in (root/folder/"proof").glob("*.json"):temp.add(doc(p)["start"])
    if list(map(len,seen))!=[856,760,64]:raise ValueError(list(map(len,seen)))
    return seen

def perm():
    return np.random.default_rng(ORDER).permutation(N)

def identities(k,p):
    if k in P.PDE:return 0,[p["initial"]]
    if k=="Volume":return 2,[p["start"]]
    if k!="Forced":raise ValueError(k)
    return 1,p["drivers"]

def release(root,prior,blind):
    seen=history(prior)
    rows=[]
    proof=[]
    arrivals=[set(),set(),set()]
    for mode in B.MODES:
        if not np.array_equal(B.geometry(mode)[1],S.IDS[mode]):raise ValueError("alias")
    x,y,t=np.transpose(S.GRID)
    for k,i,n in roster():
        p=doc(root/k/"proof"/f"{i}.json")
        j,ids=identities(k,p)
        if len(set(ids))!=(1 if j!=1 else 5)or set(ids)&(seen[j]|arrivals[j]):
            raise ValueError("overlap")
        arrivals[j].update(ids)
        f=root/k/"cache"/f"{i}.npz"
        r=root/k/"reference"/f"{i}.npz"
        if p["input"]!=sha(f.read_bytes())or p["response"]!=sha(r.read_bytes()):
            raise ValueError("integrity")
        a=read(f)["x"].reshape(n,13,20,20)
        if a[:,:,5:15,5:15].any():raise ValueError("interior")
        rows.append(a[:,12+t,x,y])
        proof.append(dict(key=k,n=n,index=i,meta=p))
    z=np.vstack(rows)[perm()]
    if (z.shape!=(N,S.N)or not np.isfinite(z).all()or np.unique(z[:,:16],axis=0).shape[0]!=N
        or np.min(np.ptp(z[:,:16],axis=1))<=0):raise ValueError("pilot")
    path=root/"cohort.json"
    write(path,dict(entries=proof,counts=list(map(len,arrivals)),prior=list(map(len,seen))))
    npfile(blind/"table.npz",x=z)
    write(blind/"blind.json",dict(cohort=sha(path.read_bytes()),n=N,table=sha((blind/"table.npz").read_bytes())))
    print(N,list(map(len,arrivals)),sha(path.read_bytes()),sha((blind/"blind.json").read_bytes()))

if __name__=="__main__":
    action=sys.argv[1]
    root=Path(sys.argv[2])
    prior=Path(sys.argv[3])
    if action=="check":print(list(map(len,history(prior))))
    elif action=="waves":waves(root,int(sys.argv[4]))
    elif action=="forced":forced(root,prior,int(sys.argv[4]))
    elif action=="volume":volume(root,int(sys.argv[4]))
    elif action=="release":release(root,prior,Path(sys.argv[4]))
    else:raise ValueError(action)
