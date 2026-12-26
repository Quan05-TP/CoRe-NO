"""Generate conditional experiments from independent states with known responses.

Data order for each case is the 67 prefix readings, the 288 possible
current reports and the future change on the 16 central cells. Neither
the full history nor the clock or crop enters the policy.
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
import math,time
import numpy as np
import torch
from span41 import rolls,readouts as O
from span41.design import REGIMES,TIMES,SCALES
from span41.selection import Instrument
from escape30 import curriculum

FOLDS=("learn","check","hold")
SEEDS=(431731,436913,439991)


def geometry(s):
    q=O.locations(s)
    core=torch.tensor([(i,j) for i in range(8,12)for j in range(8,12)],device=s.device)
    p=torch.cat([torch.cat([core,torch.full_like(core[:,:1],time)],1)for time in (2,1)])
    assert torch.equal(p,O.M.make(s,20)[1][75:107])
    return torch.cat([q,p])


def instrument():
    s=rolls.Layer(13000.,.005,"cpu")
    a=geometry(s).numpy()
    return Instrument(a[:67],a[67:355])


@torch.no_grad()
def convection(layer,seed,batch,phases,burn):
    state=layer.random(seed,batch)
    prev=None
    q=geometry(layer)
    i,j,t=q.T
    rng=np.random.default_rng(seed+871)
    for _ in range(burn):
        state,prev=layer.step(state,prev)
    offsets=(rng.random((batch,1))+np.arange(phases)/phases)%1.
    need={d*j for d in TIMES for j in range(7)}
    frames={z:{}for z in SCALES}
    # Restart the integrator at the first observation, as in design.py.
    prev=None
    for tick in range(max(need)+1):
        if tick in need:
            for nz in SCALES:frames[nz][tick]=layer.read(state,nz)
        if tick<max(need):state,prev=layer.step(state,prev)
    entry=torch.arange(batch,device=i.device)[:,None,None]
    data=[]
    for nz in SCALES:
        off=torch.tensor(np.rint(offsets*nz*3),device=i.device,dtype=torch.long)
        pos=(off[...,None]-10+j)%(nz*3)
        for gap in TIMES:
            mat=torch.stack([frames[nz][h*gap]for h in range(7)],1)
            r=mat[entry,t+4,i,pos]
            assert r.shape==(batch,phases,387)
            data.append(torch.cat([r[...,:355],r[...,355:371]-r[...,371:]],-1))
    result=torch.stack(data,2)
    assert result.shape==(batch,phases,9,371) and torch.isfinite(result).all()
    return result.cpu().numpy()


def store(path,**items):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb")as f:np.savez(f,**items)
    assert not path.exists()
    tmp.replace(path)
    print(path.name,sha256(path.read_bytes()).hexdigest(),flush=True)


def prepare(root,roles=(0,1),device="cuda"):
    root.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    torch.set_num_threads(1)
    with curriculum.exact(),rolls.threadpool_limits(1):
        for role in roles:
            # 96 independent source states per control, 32 per control otherwise.
            count,batch,phases=(3,32,12)if not role else (1,32,2)
            for j,(ra,burn)in enumerate(REGIMES):
                layer=rolls.Layer(ra,.005,device)
                for b in range(count):
                    seed=SEEDS[role]+j*127+b
                    path=root/f"heat_{role}_{j}_{b}.npz"
                    if path.is_file():continue
                    v=convection(layer,seed,batch,phases,burn)
                    store(path,data=v,seed=seed,ra=ra,burn=burn)
                    print("heat",role,j,b,v.shape,round(time.perf_counter()-start,1),flush=True)
