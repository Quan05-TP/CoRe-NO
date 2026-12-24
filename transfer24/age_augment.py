"""Matched mesh intervention training. Screen and test are excluded.

Pin separate simulation seeds, cycle both meshes throughout a balanced
design and keep each group of four signs/widths intact.
"""
from pathlib import Path
import time,sys,json
from hashlib import sha256
import numpy as np
from . import age_bank as A
G,D=A.G,A.D
N=4096
BASE=33497361897
LABEL="augmented"


def config(i):
    if not 0<=i<N:
        raise ValueError("block")
    s=BASE+104729*i
    h=(i//4)%4
    seed=s+(h-s)%4
    j=(i//16)%2
    t=(16,24,38,52)[i%4]
    if (i//32)%2:
        t+=np.random.default_rng(seed+3713).integers(-3,4)
    return seed,j,int(t)


def check():
    old={G.config(f,i)[0]for f,n in G.COUNTS.items()for i in range(n)}
    old.update(D.config(i)[0]for i in range(D.SPLITS["reserve"][1]))
    new={config(i)[0] for i in range(N)}
    if len(new)!=N or new&old:
        raise ValueError("overlap")
    for j in range(2):
        z=np.zeros((4,4),int)
        for i in range(N):
            seed,g,t=config(i)
            if j==g:
                z[seed%4,i%4]+=1
        if not np.all(z==N//32):
            raise ValueError("balance")


def trial(i):
    seed,j,t=config(i)
    nx,nz,sub=G.GRIDS[j]
    sim=G.V.Volume(seed,1,nx,nz,sub)
    p,raw,where=G.I.bump(nx,nz,np.random.default_rng(seed+391779))
    data=np.empty((4,D.FRAMES,20,20),dtype="f4")
    for a in range(t+D.FRAMES-D.INJECT):
        if a:
            for _ in range(sub):
                sim.step()
        k=a-t+D.INJECT
        if k<0:
            continue
        if k==D.INJECT:
            sim.state=np.repeat(sim.state,4,axis=0)
            sim.diss=np.repeat(sim.diss,4,axis=0)
            for r in range(2):
                sim.state[2*r,1]-=p[r]
                sim.state[2*r+1,1]+=p[r]
        data[:,k]=sim.frame()
    if (not np.isfinite(data).all() or np.abs(data).max()>3.
            or sim.no_slip()>1.e-5 or np.any(data[:,:D.INJECT]!=data[:1,:D.INJECT])):
        raise ValueError("simulation")
    return data


def file(root,i):
    return root/LABEL/f"{i:05d}.npz"


def item(root,i):
    f=file(root,i)
    with np.load(f,allow_pickle=False) as h:
        if tuple(h["config"])!=config(i):
            raise ValueError("config")
        data=h["x"]
        if data.shape!=(4,D.FRAMES,20,20)or not np.isfinite(data).all():
            raise ValueError("field")
        a=sha256(data[0,:D.INJECT].tobytes()).hexdigest()
        return data,[i,A.R.digest(f),float(h["cpu"]),a]


def generate(root,j,k):
    check()
    if not 0<=j<k:
        raise ValueError("slot")
    (root/LABEL).mkdir(exist_ok=True)
    for a,i in enumerate(range(j,N,k)):
        f=file(root,i)
        if not f.exists():
            t=time.process_time()
            data=trial(i)
            tmp=f.with_suffix(".tmp.npz")
            np.savez(tmp,x=data,config=config(i),cpu=time.process_time()-t)
            tmp.replace(f)
        _,row=item(root,i)
        if a%10==0 or i+k>=N:
            print(j,i,round(row[2],3),row[-1][:8],flush=True)


def seal(root,n):
    if not 0<n<=N or n%32:
        raise ValueError("incomplete strata")
    check()
    history={h for fold in G.COUNTS for r in json.loads((root/G.NAME/(fold+".json")).read_bytes())for h in r[3]}
    history.update(r[3]for fold in D.SPLITS for r in json.loads((root/"intervene"/(fold+".json")).read_bytes()))
    rows=[]
    for i in range(n):
        _,row=item(root,i)
        if row[-1] in history:
            raise ValueError("duplicate")
        history.add(row[-1])
        rows.append(row)
    f=root/LABEL/f"receipt{n}.json"
    if f.exists()and json.loads(f.read_bytes())!=rows:
        raise ValueError("changed")
    f.write_bytes((json.dumps(rows,indent=1)+"\n").encode())
    print(n,A.R.digest(f),sum(r[2] for r in rows))


if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="seal":
        seal(root,int(sys.argv[3]))
    else:
        generate(root,*map(int,sys.argv[2:]))
