"""Precommit choices from 69 values, then evaluate exactly one two-site purchase.

Only the final evaluation cache enumerates all 45 actions to compute uniform
and hindsight losses. No label is used here, even for the privileged cache.
"""
from pathlib import Path
import sys
import time
import torch
import numpy as np

from . import protocol as p
from .actions import POLICY, Paired, choices, counterfactual_law
from .archive import put, get, stamp
from .budget import clock, configure, purge
from .decision import Design
from .geometry import ACTIVE, PAIRS
from .measure import decision_input, ordered_packet
from .policy_fit import restored
from .predict import BATCH, bundle, already, store, verified, read_batch
from .schedule import wait_lane
from .small import old_state

DETERMINISTIC=tuple(k for k in p.POLICIES if k!="Uniform")


def policies(root,method,slot,tick,device):
    home=root/f"{method}_{tick}"
    source=get(home/f"source{slot}.json")
    items={}
    codes={}
    for name in POLICY:
        f=home/f"{name}{slot}.pt"
        rec=get(f.with_suffix(".json"))
        assert rec["file"]==stamp(f)and rec["bank"]==source["train"]
        codes[name]=rec["file"]
        net=Paired(name)
        net.load_state_dict(old_state(f,"cpu")[tick])
        items[name]=net.to(device).eval()
    return items,torch.tensor(source["fixed"],device=device),codes


@torch.no_grad()
def choose(common,bank,default,design,device,batch=BATCH):
    assert common.shape[1]==71
    data=torch.as_tensor(common,device=device)
    start=clock(device)
    info=torch.cat([counterfactual_law(design,q)for q in data.split(batch)])
    first=clock(device)
    code=data[:,69].long()
    selected=choices(bank,default,code,info)
    stop=clock(device)
    assert set(selected)==set(DETERMINISTIC)
    idx=torch.stack([selected[k]for k in DETERMINISTIC],0).cpu().numpy()
    if np.any((idx<0)|(idx>=len(PAIRS))):raise ValueError("out of range")
    return idx.astype("u1"),[first-start,stop-first]


def choose_panel(x,t,bank,default,design,device):
    selected=[]
    times=[]
    for layout in ACTIVE:
        q=decision_input(x,t,layout)
        actions,seconds=choose(q,bank,default,design,device)
        selected.append(actions)
        times.append(seconds)
    return np.stack(selected,1),times


def decision_files(home,panel,slot):
    for method in p.READERS:
        for tick in p.MILESTONES:
            yield method,tick,home/panel/f"order_{method}_{slot}_{tick}.json"


def commit(dest,slot,inputs,trained,device):
    design=Design().to(device)
    out={}
    for panel in p.NAMES:
        x,t,source=bundle(inputs,panel)
        for method,tick,meta in decision_files(dest,panel,slot):
            bank,default,weights=policies(trained,method,slot,tick,device)
            if not already(meta,source):
                arr,times=choose_panel(x,t,bank,default,design,device)
                store(meta,source,dict(actions=arr),policies=list(DETERMINISTIC),
                      weights=weights,seconds=times,first_reads=69,
                      fixed=default.tolist(),tick=tick,method=method)
            q=get(meta)
            assert q["weights"]==weights and q["fixed"]==default.tolist()
            out[panel+"/"+meta.name]=stamp(meta)
        print("orders",slot,panel,flush=True)
    put(dest/f"order_seal{slot}.json",out)


@torch.no_grad()
def paid(net,x,t,layout,action,device,batch=BATCH):
    q=ordered_packet(x,t,layout,action)
    data=torch.as_tensor(q.data,device=device)
    valid=torch.as_tensor(q.mask,device=device)
    step=torch.zeros(len(x),dtype=torch.long,device=device)
    u=clock(device)
    y,_=read_batch(net,data,valid,step,False,batch)
    return y,clock(device)-u


@torch.no_grad()
def populate(net,x,t,selector,device):
    n=len(x)
    table=np.empty((len(ACTIVE),len(PAIRS),n,16),dtype="f")
    cost=[]
    verify_max=0.
    for j,layout in enumerate(ACTIVE):
        elapsed=0.
        for a in range(len(PAIRS)):
            z,sec=paid(net,x,t,layout,np.full(n,a,dtype="i8"),device)
            table[j,a]=z.cpu().numpy()
            elapsed+=sec
        # Verify the gathered result against an actual masked deployment.
        act=selector[j].astype("i8")
        y,direct=paid(net,x,t,layout,act,device)
        selected=table[j,act,np.arange(n)]
        z=y.cpu().numpy()
        scale=np.maximum(1.e-12,np.abs(z).max(1,keepdims=True))
        err=np.max(abs(z-selected)/scale)
        if err>1.e-4:raise ValueError(("paid cache mismatch",err))
        verify_max=max(verify_max,float(err))
        cost.append([elapsed,direct])
    return table,cost,verify_max


def replay(dest,slot,inputs,base,device):
    from .graph import Forward
    proof=dest/f"order_seal{slot}.json"
    signatures=get(proof)
    for panel in p.NAMES:
        x,t,source=bundle(inputs,panel)
        for method,tick,meta in decision_files(dest,panel,slot):
            assert signatures[panel+"/"+meta.name]==stamp(meta)
            doc=get(meta)
            assert doc["source"]==source
            idx=verified(meta.parent,doc["values"]["actions"])
            selector=idx[DETERMINISTIC.index(p.DECISION)]
            key=dest/panel/f"pay_{method}_{slot}_{tick}.json"
            w=stamp(base/"models"/f"{method}_{slot}.pt")
            if already(key,source):
                q=get(key)
                assert q["weights"]==w and q["seal"]==stamp(proof)
                continue
            a=clock(device)
            net=Forward(restored(base,method,slot,tick,device),False)
            start=clock(device)
            table,cost,err=populate(net,x,t,selector,device)
            store(key,source,dict(table=table),seal=stamp(proof),weights=w,
                  tick=tick,method=method,seconds=cost,max_error=err,total=clock(device)-start,
                  setup=start-a,batch=BATCH,graph=True)
            del table,net
            print("paid",slot,panel,method,tick,round(clock(device)-start,2),flush=True)


def main(args):
    configure()
    dest=Path(args[0])
    slot=int(args[1])
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    prior,inputs,base,trained=map(Path,args[2:6])
    wait_lane(prior,slot)
    commit(dest,slot,inputs,trained,"cuda")
    purge()
    replay(dest,slot,inputs,base,"cuda")
    print("end",slot,flush=True)


if __name__=="__main__":main(sys.argv[1:])
