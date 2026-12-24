"""Historical selection with fully independent development partitions."""
import sys,time
from pathlib import Path
import numpy as np
from . import design as D
from .rays import archive
from transfer24 import sets as S, crossing as G
B,V=D.B,D.V
FAMILIES=("Wave-Layer","Wave-Gauss","Plate","Pulse")


def bank(root,work):
    grid=D.sites()
    result=[]
    for k in FAMILIES[:2]:
        rows=archive(work,k,128)[:,-15:]
        result.append(D.trajectory(rows,grid))
    g=[]
    for i in S.index("cal","plate")[:14]:
        with np.load(root/"training/plate"/f"draw{i:05d}.npz",allow_pickle=False)as a:
            u=a["trajectory"]
            v=u[:,S.TIMES[:,None]+np.arange(-12,3)]
            g.append(D.trajectory(v.reshape(-1,15,20,20),grid))
    result.append(np.concatenate(g))
    g=[]
    for i in range(80):
        with np.load(G.location(root,"screen",i),allow_pickle=False)as a:
            u=a["frame"]
            v=u[:,:,np.array(G.WINDOWS)[:,None]+np.arange(15)]
            g.append(D.trajectory(v,grid).transpose(0,2,1,3).reshape(-1,len(grid)+16))
    result.append(np.concatenate(g))
    return result


def reduction(t,p):
    def r(a):
        return np.sqrt(np.mean(a*a,-1)).mean()
    return 100.*(1.-r(p-t)/r(t))


def simulate(cache,layer,n,limit):
    path=cache/f"sim_{int(layer)}_{n}_{limit}.npy"
    if not path.exists():
        grid=D.sites()
        rows=[]
        tick=time.process_time()
        for j in range(0,limit,64):
            v=V.draw(j,64,n,layer)
            rows.append(D.trajectory(v[:,-15:],grid))
            if j%512==0:
                print("generated",layer,j,round(time.process_time()-tick,2),flush=True)
        z=np.concatenate(rows)
        tmp=path.with_suffix(".tmp.npy")
        np.save(tmp,z,allow_pickle=False)
        tmp.replace(path)
    return np.load(path,allow_pickle=False,mmap_mode="r")


def build(cases):
    x,y,h,a=cases
    db=[D.prototype(z,0.)for z in (x,y,h,a)]
    signed=(a[1::2]-a[::2])*.5
    db.append(D.prototype(signed,0.))
    c=list(db)
    sets={m:B.geometry(m)[1]for m in B.MODES}
    for name,ids in (("Layer",[0]),("Smooth",[1]),("Pressure",[0,1]),("Heat",[2,3]),
                     ("Mixed",[0,1,2,3]),("Signed",[2,3,4]),("All",[0,1,2,3,4])):
        es,w=D.greedy([c[i]for i in ids])
        sets[name]=es
    return sets,c


def score(sets,train,dev,covs):
    for m,idx in sets.items():
        D.check(D.sites()[idx])
        values=[]
        for i,(a,t)in enumerate(zip(train,dev)):
            z=np.concatenate([a,t])[:,np.r_[idx,np.arange(-16,0)]]
            p=D.supervised(z,len(a),.5 if i>=2 else 0.)
            y=t[:,-16:]
            values.append(reduction(y,p))
            if i==3:
                values.append(reduction(y[1::2]-y[::2],p[1::2]-p[::2]))
        q=[100.*(1.-np.sqrt(max(0.,D.oracle(c,idx))))for c in covs]
        print(m,*np.round(values,2),"linear proxy",*np.round(q,2),flush=True)


def make(root,out,work,n=60,b=2048):
    d=out/"explore"
    d.mkdir(exist_ok=True)
    a=bank(root,work)
    h=[x[:len(x)//2]for x in a[2:]]
    train=[simulate(d,i,n,b)for i in (True,False)]+h
    sets,covs=build(train)
    np.savez(d/f"array{b}.npz",**sets,grid=D.sites())
    score(sets,train,a[:2]+[x[len(x)//2:]for x in a[2:]],covs)


if __name__=="__main__":
    make(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
