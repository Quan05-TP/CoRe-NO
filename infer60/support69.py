"""Support-only prediction and decision. All offline predictions on proxies
are made by the frozen paired anchors, with the same nominal unit timestep.
"""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.budget import clock,configure,purge
from reach53.aperture import make_packet
from reach53.horizon_forecast import kernels,traces
from .ledger69 import (ar,save,thefile,split,history,plans,tag,edge,layout,units,HISTORY,
                       SLOTS,TICKS,PRIMARY,PROXIES,NAMES,N,REGISTER,COUNTS,STRATEGY,MODEL,GRID)
from .match68 import get
from . import adapt68 as op

FOLDER="exterior69a"
EXPOSURES=op.DECISIONS+STRATEGY
READOUT=op.METHODS+MODEL
assert len(set(EXPOSURES))==len(EXPOSURES) and len(set(READOUT))==len(READOUT)
BATCH=256
CPU=("AKR","Trace")
GPU=tuple(k for k in op.ANCHORS if k not in CPU)
HPLANS=tuple((p,g)for p,g in plans()if p in HISTORY)
EXT_FIELDS=op.EVIDENCE


def anchor_file(home,p,g,slot,tick,name):
    root=home/FOLDER/("shared"if name in CPU else tick+"/"+str(slot))
    return thefile(root/name,tag(g,p))


def make_support(x,g):
    assert x.shape[1:]==(PROXIES,N,75)
    v=x.reshape(-1,N,75)
    q,s=zip(*(units(np.ascontiguousarray(v[:,j]))for j in range(N)))
    packets=np.stack([make_packet(z,j,g,np.ones(len(z)))for j,z in enumerate(q)],axis=1)
    return packets,np.stack(s,1)


def fixture(home,p,g,r):
    x,y=history(home,p,g,r)
    pack,scale=make_support(x,g)
    return pack,scale


def eval_anchor(home,p,g,slot,tick,name,values,scale,model=None):
    dst=anchor_file(home,p,g,slot,tick,name)
    if name in CPU:
        fn=kernels if name=="AKR" else traces
        t=time.monotonic()
        pred=np.stack([fn(values[:,j,:75].astype("d"),z)[name]for j,z in enumerate(layout(p,g))],1)
        seconds=time.monotonic()-t
    else:
        if callable(getattr(model,"geometry",None)):model.geometry(g,edge(p))
        t=clock("cuda")
        result=torch.stack([torch.cat([model(b)for b in values[:,j].contiguous().split(BATCH)],0)
                                for j in range(N)],1)
        seconds=clock("cuda")-t
        pred=result.cpu().numpy()
    scaled=(pred.astype("f")*scale).reshape(-1,PROXIES,N,16)
    assert np.isfinite(scaled).all()
    return save(dst,v=scaled),seconds


def precompute(home,slot):
    """Do only untrained exterior work in advance of network scoring."""
    configure()
    r=split(home)
    if slot>=len(HPLANS):
        print("end",slot,flush=True)
        return
    p,g=HPLANS[slot]
    name=tag(g,p)
    log=home/FOLDER/"shared"/(name+".json")
    if not log.exists():
        values,scale=fixture(home,p,g,r)
        records={k:eval_anchor(home,p,g,slot,"time",k,values,scale)for k in CPU}
        ar.put(log,dict(split=REGISTER,records=records))
    assert ar.get(log)["split"]==REGISTER
    print("end",slot,flush=True)


def known(home,p,g):
    log=home/FOLDER/"shared"/(tag(g,p)+".json")
    assert ar.get(log)["split"]==REGISTER
    return ar.get(log)["records"]


@torch.no_grad()
def network(home,slot,tick,rows):
    r=split(home)
    arrays={}
    for p,g in HPLANS:
        a,s=fixture(home,p,g,r)
        arrays[p,g]=(torch.from_numpy(a).cuda(),s)
    records={}
    for k in GPU:
        purge()
        net,info=get(home,slot,k,tick)
        assert info["file"]==rows["read/both/"+k]
        for p,g in HPLANS:
            z=tag(g,p)
            if z not in records:records[z]=dict(known(home,p,g))
            records[z][k]=eval_anchor(home,p,g,slot,tick,k,*arrays[p,g],net)
        del net
        print("support",slot,tick,k,flush=True)
    return records


def record(home,p,g,slot,tick,file,k):
    f=anchor_file(home,p,g,slot,tick,k)
    raw=ar.load(f,file[tag(g,p)][k][0])
    y=raw["v"]
    assert set(raw)=={"v"}and y.dtype==np.float64 and y.shape[1:]==(PROXIES,N,16)
    assert y.shape[0]*len(GRID[p][2])==COUNTS[p]and np.isfinite(y).all()
    return y


def tt(v,device):return torch.as_tensor(v,dtype=torch.double,device=device)


@torch.no_grad()
def decisions(home,p,g,slot,tick,file,reg,pilot,prior,device="cuda",batch=32):
    x,y=history(home,p,g,reg)
    z=record(home,p,g,slot,tick,file,PRIMARY)
    t=pilot.reshape(len(x),-1,27)
    prior=prior.reshape(len(x),-1,N)
    elapsed=clock(device)
    values=[]
    for a in range(0,len(x),batch):
        sl=slice(a,a+batch)
        args=[tt(v[sl],device)for v in (x,y,z,t)]
        values.append(op.decide(*args,layout(p,g),tt(prior[sl],device)))
    actions,gains,score=[torch.cat(q).flatten(0,1) for q in zip(*values)]
    paused=clock(device)
    assert torch.equal(actions[:,0],score.argmin(1))and gains.shape==(len(pilot),N)
    result=dict(exterior=actions.cpu().numpy().astype("u1"),gains=gains.cpu().numpy(),
                design=score.cpu().numpy())
    return result,paused-elapsed


def audit(home,slot,tick,records):
    assert set(records)=={tag(g,p)for p,g in HPLANS}
    counts=[]
    for p,g in HPLANS:
        z=tag(g,p)
        assert set(records[z])==set(op.ANCHORS)
        for k in op.ANCHORS:
            f=anchor_file(home,p,g,slot,tick,k)
            h,seconds=records[z][k]
            assert ar.stamp(f)==h and seconds>0.
            counts.append(dict(panel=p,gap=g,slot=slot,clock=tick,reader=k,seconds=seconds,
                 rows=COUNTS[p]//len(GRID[p][2])*PROXIES*N,sha=h))
    return counts


if __name__=="__main__":
    job,i,root=sys.argv[1:]
    assert job==FOLDER
    precompute(Path(root),int(i))
