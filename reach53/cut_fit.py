"""Fit all readers with the same random station outages. No privileged targets."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .archive import get,stamp,put
from .budget import fit,common_loss,configure,purge,digest,clock
from .evaluate import await_fit
from .schedule import (bank,held_source,primary_rows,selection,BASELINES,search_schedule,
                       COSTS,pipeline,label,validate_record,snapshot)
from .source import CATALOG
from .stencil import MODES,model,tables

RIVALS=BASELINES+("FreeGain","Flow","RelayPlain","RelayEnergy","RelayWide","NoExchange",
                  "NoCorrelation","Transport")
ARMS=RIVALS+MODES
NOMINEE="Stencil"
BUDGET=(135.,16384)
TUNING=(42.,6144)


def outage(rows,seed,full=False,step=32768):
    """Keep the original packet and target indices, append 75 validity bits."""
    device=rows.device
    rng=np.random.default_rng(seed)
    cols=np.arange(75)
    size=np.array([75//l.frames for l,_ in CATALOG])
    sizes=size[rows[:,75].long().cpu().numpy()]
    masks=[]
    for i in range(0,len(rows),step):
        k=sizes[i:i+step]
        # 25% full, 50% random five, 25% one to nine outages. Entire traces.
        # CPU stream is invariant to chunk length and GPU properties.
        v=rng.random((len(k),27),dtype=np.float32)
        coin=(4*v[:,0]).astype(int)
        r=(9*v[:,1]).astype(int)+1
        drop=np.where(coin==0,0,np.where(coin==1,r,5))
        if full:drop[:]=5
        u=v[:,2:]+2.*(cols[:25]>=k[:,None])
        order=u.argsort(axis=1,kind="stable").argsort(axis=1)
        site=cols%k[:,None]
        masks.append(torch.from_numpy(np.take_along_axis(order,site,axis=1)>=drop[:,None]))
    valid=torch.cat(masks).to(device)
    z=torch.cat([rows,valid.float()],1)
    z[:,:75].masked_fill_(~valid,0.)
    return z


class Masked(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.reader=model(kind)
        self.valid=None

    @property
    def public(self):
        return self.reader.public

    def estimate(self,x):
        return self.reader.estimate(x,self.valid)

    def forward(self,x):
        return self.reader(x[:,:77],x[:,77:].bool())


def objective(net,batch,weight):
    # Only the source losses see indices 77..124. Store the graph input
    # tensor for this forward only. The reader receives a packet and mask.
    net.valid=batch[:,125:].bool()
    try:return common_loss(net,batch[:,:125],weight)
    finally:net.valid=None


def measure(net,rows,cap):
    class Score:
        def __init__(self):self.part=0
        def __call__(self,x):
            j=self.part
            self.part+=len(x)
            return net(torch.cat((x,mask[j:self.part]),1))
    mask=torch.cat([rows[::2,125:],rows[1::2,125:]])
    return selection(Score(),rows[:,:125],cap)


def optimize(m,pool,r,lr,search):
    purge()
    tables.cache_clear()
    limit,steps=TUNING if search else BUDGET
    print("begin",m,r,lr,flush=True)
    return fit(m,pool,r,lr=lr,limit=limit,steps=steps,factory=Masked,loss_fn=objective)


def search(dest,slot,source):
    training=outage(bank(source,3,count=64),83313)
    validation=outage(primary_rows(held_source(source,4)),83314,True)
    key=digest(training)
    check=digest(validation)
    logs=dest/"search"
    logs.mkdir(parents=True,exist_ok=True)
    jobs=search_schedule(ARMS)[slot]
    print("search",slot,len(jobs),key,check,flush=True)
    for m,r,lr in jobs:
        path=logs/(label(m,r,lr)+".json")
        if path.exists():
            q=get(path)
            validate_record(q,m,r,lr,*TUNING)
            assert q["training"]==key and q["validation"]==check
            continue
        net,stats,states=optimize(m,training,r,lr,True)
        stats["gpu"]=torch.cuda.get_device_name()
        start=clock("cuda")
        metrics={}
        for tick in COSTS:
            net.load_state_dict(states[tick])
            metrics[tick]=measure(net,validation,48 if m in ("MaskedFNO","FLRONet") else 128)
        put(path,dict(stats=stats,slot=slot,metrics=metrics,evaluation=clock("cuda")-start,
                      training=key,validation=check))
        del states,net
        print("done",slot,m,r,lr,flush=True)
    put(logs/f"finished{slot}.json",dict(count=len(jobs),slot=slot))


def train(dest,slot,source):
    pool=outage(bank(source,5),83315)
    key=digest(pool)
    print("final",len(pool),key,flush=True)
    models=dest/"models"
    models.mkdir(parents=True,exist_ok=True)
    for m,r,lr in pipeline(dest,slot,ARMS):
        f=models/f"{m}_{slot}.json"
        state=f.with_suffix(".pt")
        if f.exists():
            q=get(f)
            validate_record(q,m,r,lr,*BUDGET)
            assert q["file"]==stamp(state) and q["training"]==key
            continue
        net,stats,states=optimize(m,pool,r,lr,False)
        stats["gpu"]=torch.cuda.get_device_name()
        saved=snapshot(state,states)
        put(f,dict(stats=stats,training=key,slot=slot,file=saved))
        print("trained",m,slot,stats["used"],flush=True)
        del states,net


def run(dest,slot,prior,fitroot):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=18000)
    search(dest,slot,fitroot/"banks")
    train(dest,slot,fitroot/"banks")
    print("end",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
