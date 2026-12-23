"""Independent wave starts and convection drivers. Read no previous target."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json,sys
import numpy as np
from observatory.h19 import pdegym as P, convection as F
from observatory.h20 import collect as H
from observatory.h22 import reserve as R

WAVES=tuple(range(9732-7008,9972-7008))
HEAT=(*range(8,44),*range(116,120))
MIX=tuple((k,j) for k,n in (("train",3),("valid",1),("test",1)) for j in range(n))
N=710


def prior(work,h22):
    w,f,_=R.history(work)
    for k in [*P.PDE,"Forced"]:
        for i in (R.HEAT if k=="Forced"else R.WAVES):
            entry=R.doc(h22/"sealed"/k/"proof"/(str(i)+".json"))
            if k=="Forced":f.update(entry["drivers"])
            else:w.add(entry["initial"])
    if len(w)!=1336 or len(f)!=1000:raise ValueError("history")
    if set(HEAT)&set((*R.HEAT,*H.SETTINGS,*F.FORCED))or len(set(HEAT))!=40:raise ValueError("groups")
    if set(WAVES)&set(R.WAVES):raise ValueError("indices")
    return w,f


def raw_wave(root,workers):
    for k in P.PDE:
        f=root/k/"shard.json"
        if not f.exists():
            mapping=P.catalogue(root,k,WAVES)
            P.write(f,dict(path=P.url(k),size=P.PDE[k][2],table=mapping))
        values=P.catalogue(root,k)
        if sorted(map(int,values))!=list(WAVES):raise ValueError("wave IDs")
        if len({v for row in values.values()for v in row})!=len(WAVES)*P.PDE[k][1]:
            raise ValueError("overlap")
        H.parallel(WAVES,lambda i:P.sample(root,k,i),workers)
        if not all(R.doc(root/k/"proof"/f"{i}.json")["global_id"]==7008+i for i in WAVES):
            raise ValueError("global offset")
        print("complete",k,len(WAVES),flush=True)


def forcing(root,work,workers):
    H.parallel(HEAT,lambda i:F.heating(root,work/"h16",i),workers)
    print("complete forcing",len(HEAT),flush=True)


def roster():
    for k in P.PDE:
        for i in WAVES:yield k,i,1
    for i in HEAT:yield "Forced",i,5
    for i in range(len(MIX)):yield "Mixing",i,6


def perm():
    return np.random.default_rng(949114).permutation(N)


def release(root,work,h22,folder):
    from observatory.h22 import panel
    seen=[*prior(work,h22),set()]
    rows=[]
    proof=[]
    i,j,t=np.transpose(R.S.GRID)
    for k,ix,n in roster():
        path=root/k
        p=R.doc(path/"proof"/f"{ix}.json")
        if k=="Mixing":
            g=2
            ids=[p["start"]]
            if tuple(p["key"])!=MIX[ix]:raise ValueError("group key")
        else:g,ids=R.identities(k,p)
        if len(set(ids))!=(n if g==1 else 1) or set(ids)&seen[g]:raise ValueError((k,ix,"overlap"))
        seen[g].update(ids)
        f=path/"cache"/f"{ix}.npz"
        r=path/"reference"/f"{ix}.npz"
        if p["input"]!=P.sha(f.read_bytes()) or p["response"]!=P.sha(r.read_bytes()):
            raise ValueError("altered record")
        x=P.read(f)["x"].reshape(n,13,20,20)
        if x[:,:,5:15,5:15].any():raise ValueError("mask")
        rows.append(x[:,12+t,i,j])
        proof.append(dict(key=k,n=n,index=ix,meta=p))
    z=np.ascontiguousarray(np.concatenate(rows)[perm()],dtype="<f4")
    pilot=panel.pilots(z)
    if z.shape!=(N,124)or not np.isfinite(z).all()or len(pilot)!=N or np.ptp(z[:,:16],axis=1).min()<=0:
        raise ValueError("pilot")
    old=panel.pilots(panel.release(h22/"blind"))
    old.update(panel.pilots(panel.exterior.release([work/"h20b",work/"h21b",work/"h21p"])))
    if old & pilot or list(map(len,seen))!=[1816,1200,5]:raise ValueError("non-disjoint")
    out=root/"cohort.json"
    P.write(out,dict(entries=proof,counts=list(map(len,seen))))
    P.npfile(folder/"table.npz",x=z)
    P.write(folder/"blind.json",dict(cohort=P.sha(out.read_bytes()),n=N,
                table=P.sha((folder/"table.npz").read_bytes())))
    print("release",N,len(proof),P.sha((folder/"blind.json").read_bytes()),P.sha(z.tobytes()))


if __name__=="__main__":
    job=sys.argv[1]
    root,work,h22=map(Path,sys.argv[2:5])
    if job=="check":print(list(map(len,prior(work,h22))))
    elif job=="wave":raw_wave(root,int(sys.argv[5]))
    elif job=="heat":forcing(root,work,int(sys.argv[5]))
    elif job=="release":release(root,work,h22,Path(sys.argv[5]))
    else:raise ValueError("job")
