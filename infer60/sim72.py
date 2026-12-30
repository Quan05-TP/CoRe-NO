"""Balanced paired transfer tasks across independent source libraries.

H70's numerical simulations and H69's random evolutions are source only.
Reconstruction and acquisition never share an episode. Numerical rollouts
are partitioned by entire run before selecting translations.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure,clock
from . import fields70 as numeric,world69 as random,episodes69 as data,transport72 as tr
from .registry import save,ar,table,SLOTS

ROOT="spectra72a"
MODES=("learn","decide")
N=128
COUNT=N*192*2
SIDE=(0,-1,1)
DRAWS=(N,N)
STEPS=7


def catalog(i):
    # 192 blocks per source. Choose random evolutions across two cohorts,
    # giving each of the twelve stochastic mechanisms the same weight.
    for arch in range(2):
        for j in (range(8)if arch==0 else range(2)):
            for k in range(6 if arch==0 else 12):
                for b in range(2 if arch==0 else 4):
                    for g in (14,4):
                        yield (arch,(i+j)%8,k,b,g)


def item(home,token,mode):
    arch,j,k,b,g=token
    if arch==0:
        f=numeric.path(home,"choose",j,k,b)
        d=ar.get(f.with_suffix(".json"))
        assert d["seed"]==numeric.seed("choose",j,k,b)
        ids=np.arange(numeric.N*numeric.COPIES).reshape(numeric.N,numeric.COPIES)
        pool=ids[MODES.index(mode)::2].ravel()
        z=ar.load(f.with_suffix(".npz"),d["sha"])
        return [z[c+str(g)]for c in ("h","q","y")],pool,d["sha"]
    role="choice"
    f=random.folder(home,role,j,g)/(random.KINDS[k]+".npz")
    d=ar.get(f.with_suffix(".json"))
    assert d["seed"]==random.salt(role,j,g,k)
    pool=np.arange(d["n"]).reshape(2,4,-1)[MODES.index(mode),b]
    z=ar.load(f,d["sha"])
    return [z[c]for c in ("h","q","y")],pool,d["sha"]


def sample(home,i,mode,index,token,device):
    rows,pool,key=item(home,token,mode)
    rng=np.random.default_rng(72300211+300000*i+10000*MODES.index(mode)+index)
    n=DRAWS[MODES.index(mode)]
    ids=rng.permutation(pool)[:n]
    types=rng.permutation(6)[np.arange(n)%6]
    order=np.argsort(types,kind="stable")
    ids,types=ids[order],types[order]
    assert len(np.unique(ids))==n and np.isin(ids,pool).all()
    h,q,y=[torch.as_tensor(v[ids],device=device)for v in rows]
    cert=dict(key=key,token=list(token),ids=ar.sha(ids.tobytes()),actions=ar.sha(types.tobytes()))
    return h,q,y,types,cert


def maps(h,g,variant="Full"):
    z=[]
    for j in SIDE:
        m=torch.cat([tr.features(a,g,cycles=STEPS,side=j,variant=variant)for a in h.split(64)])
        z.append(m)
    return torch.stack(z,1)


def groups(i):
    series=list(catalog(i))
    assert len(series)==384
    return series


def batches(home,i,mode,device="cuda",maxblocks=None):
    for idx,t in enumerate(groups(i)):
        if maxblocks is not None and idx>=maxblocks:break
        h,q,y,a,rec=sample(home,i,mode,idx,t,device)
        yield idx,t[-1],h,q,y,a,rec


@torch.no_grad()
def dry(home,i,device="cuda"):
    # Validate all layouts with both source libraries before fitting.
    for k in (0,1,192,193):
        token=groups(i)[k]
        h,_,_,_,_=sample(home,i,"learn",k,token,device)
        g=token[-1]
        s=maps(h,g)
        for j in range(3):
            for a in range(6):
                w,_,_=tr.operator(s[:,j],g,a)
                assert w.isfinite().all()
        print("complete",i,k,flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    stage,i,path=sys.argv[1:]
    configure()
    dry(Path(path),int(i))
