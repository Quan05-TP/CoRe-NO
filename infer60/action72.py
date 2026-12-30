"""Use measured exterior counterfactuals to infer the cost of a purchase.

The training label is the realized error of the signed reader on a
different source trajectory. No optional contemporary value is an input.
"""
from pathlib import Path
import torch,sys,time
from torch import nn
from torch.nn import functional as F
import numpy as np
from reach53.budget import configure,fit,digest,purge,clock
from reach53.schedule import snapshot,validate_record
from reach53.frontier_train import restore
from . import evidence72 as e, build72 as base, radial72 as head,sim72 as sim
from .registry import ar,save,SLOTS,TICKS,checked
from .fit import sequence

STORE="purchases72a"
FIT="choice72a"
MAIN="Contrast"
NAMES=(MAIN,"MeanCost","NoRecord","NoCurrent","PairOrder","PooledCost","ScreenLoss")
RATE=.00054
STEPS=12288
LIMIT=30.
SEED=7227200
N=6
FEATURES=e.POLICY
SIZE=N*FEATURES


def history(g,x,y,maps,pilot,reader):
    """Full query axis is parallel only. History-only packets have H rows."""
    rows=[]
    for a in range(N):
        v=x[:,:,a]
        z,u=e.form(g,a,v,y,maps,reader)
        _,features=e.ordered(g,a,v,pilot,z,y,u)
        rows.append(features)
    return torch.stack(rows,2)


def paired(g,x,y,maps,packet,target,reader,model):
    cost=[]
    features=[]
    for a in range(N):
        z,u=e.encode(g,a,x[:,:,a],y,packet[:,None,a],maps,reader)
        features.append(z[:,0,:FEATURES])
        out=model(z[:,0])[0].double()*u[:,0]
        err=out-target.double()
        diff=e.rms(e.ctr(err))
        full=e.rms(err)
        cost.append(torch.cat((diff,full),-1))
    value=torch.stack(cost,1)
    pilots=packet[:,0,:27]
    scale=e.pilot(pilots)[0]
    # Same scale on all designs, irrespective of which layout wins.
    # Only labels are rescaled, not predicted test outcomes.
    denom=e.rms(e.ctr(target.double()))+.01*e.rms(target.double())+.015*scale
    units=(value/denom[:,:,None]).clamp_max(10.)
    enc=torch.stack(features,1)
    result=torch.cat((enc.flatten(1),units.flatten(1).float()),-1)
    assert result.shape==(len(packet),SIZE+12) and result.isfinite().all()
    return result


def proof(home,i):
    files={}
    models={}
    anchors,h=base.models(home,i)
    for t in TICKS:
        models[t],d=head.get(home,i,t)
        files[t]=d["file"]
    return anchors,models,dict(base=h,models=files)


def labels(home,i,tick):
    root=home/STORE/str(i)
    q=ar.get(root/"proof.json")
    parts=[]
    assert q["parent"]["models"][tick]==head.verify(home,i,tick,head.MAIN)[0]["file"]
    for k in q["parts"]:
        f=root/(k+".npz")
        doc=checked(f.with_suffix(".json"),q["parts"][k])
        assert doc["id"]==k and doc["parent"]==q["parent"]
        parts.append(torch.as_tensor(ar.load(f,doc["sha"])[tick],device="cuda"))
    data=torch.cat(parts)
    assert data.isfinite().all() and data.shape==(sim.COUNT,SIZE+12)
    return data,dict(key=digest(data),n=len(data),tick=tick,proof=ar.stamp(root/"proof.json"))


@torch.no_grad()
def build(home,i):
    anchors,models,parent=proof(home,i)
    folder=home/STORE/str(i)
    folder.mkdir(exist_ok=True,parents=True)
    done={}
    parts=sim.groups(i)
    per=16
    for start in range(0,len(parts),per):
        name=f"rows{start:04d}"
        f=folder/(name+".npz")
        stamp=f.with_suffix(".json")
        if not stamp.exists():
            batches={t:[]for t in TICKS}
            sources=[]
            since=clock("cuda")
            for idx in range(start,start+per):
                token=parts[idx]
                g=token[-1]
                h,q,target,a,rec=sim.sample(home,i,"decide",idx,token,"cuda")
                x,y,values=base.shape(g,h,q)
                maps=sim.maps(h,g)
                sources.append(rec)
                for t in TICKS:
                    z=paired(g,x,y,maps,values,target,anchors[t],models[t])
                    batches[t].append(z)
                    if idx in (0,1,192,193):
                        # Recompute without passing optional observations
                        # into history() or into its construction.
                        u=history(g,x,y,maps,values[:,0:1,:27],anchors[t])
                        torch.testing.assert_close(u[:,0].flatten(1),z[:,:SIZE],
                                                  atol=.0003,rtol=.0003)
                if idx==0:print("first",i,z.shape,flush=True)
            sha=save(f,**{k:torch.cat(v).cpu().numpy()for k,v in batches.items()})
            ar.put(stamp,dict(sha=sha,parent=parent,id=name,sources=sources,
                         seconds=clock("cuda")-since,slot=i))
        d=ar.get(stamp)
        assert d["sha"]==ar.stamp(f) and d["id"]==name and d["parent"]==parent
        done[name]=ar.stamp(stamp)
        print("complete",i,name,round(d["seconds"],3),flush=True)
    ar.put(folder/"proof.json",dict(parts=done,parent=parent,slot=i))
    for tick in TICKS:
        _,doc=labels(home,i,tick)
        print("verified",i,tick,doc["n"],doc["key"],flush=True)


class Choice(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in NAMES
        self.name=name
        mask=torch.ones(FEATURES)
        if name=="NoRecord":mask[e.PILOT:]=0.
        if name=="NoCurrent":
            # Remove pilot, similarity and all ratios involving current scale.
            mask[:14]=0.
            start=e.PILOT
            width=e.L*(3*e.K+1)
            mask[start+width-e.L:start+2*width]=0.
            mask[-31:]=0.
        self.register_buffer("mask",mask)
        self.phi=nn.Sequential(nn.Linear(FEATURES,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.net=nn.Sequential(nn.Linear(288,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),
                              nn.Linear(48,4))

    def forward(self,x):
        a=self.phi(x.view(-1,N,FEATURES)*self.mask)
        avg=a.mean(1,True)
        v=self.net(torch.cat((a,a-avg,avg.expand_as(a)),2))
        cost=v[...,0]-v[...,0].mean(-1,True)
        average=v[...,1]
        win=v[...,2]
        upper=v[...,3]
        if self.name=="MeanCost":rule=average
        elif self.name=="PooledCost":rule=v[...,0]
        elif self.name=="PairOrder":rule=-win
        elif self.name=="ScreenLoss":rule=upper
        else:rule=cost
        return rule,torch.stack((cost,average,win,upper),-1)


def loss(model,row,weight=.36):
    _,out=model(row[:,:SIZE])
    center,full=row[:,SIZE:].view(-1,N,2).unbind(-1)
    z=.94*center+.06*full
    relative=z-z.mean(-1,True)
    cost,level,win,upper=out.unbind(-1)
    grad=relative*6.
    if model.name=="PooledCost":
        return F.smooth_l1_loss(cost,grad)
    obj=(cost-grad).square().mean()
    err=upper-grad
    pair=win[:,:,None]-win[:,None,:]
    diff=relative[:,None,:]-relative[:,:,None]
    rank=F.binary_cross_entropy_with_logits(pair,torch.sigmoid(20.*diff))
    tail=(torch.relu(err)*.20+torch.relu(-err)*.8).mean()
    return obj+.2*F.smooth_l1_loss(level,z)+.1*tail+.12*rank


def dest(home,i,t):return home/FIT/t/str(i)


def verify(home,i,t,k):
    root=dest(home,i,t)
    data=ar.get(root/"source.json")
    f=root/(k+".json")
    rec=ar.get(f)
    validate_record(rec,k,SEED+i,RATE,LIMIT,STEPS)
    assert data["tick"]==t and rec["key"]==data["key"] and rec["proof"]==data["proof"]
    assert data["proof"]==ar.stamp(home/STORE/str(i)/"proof.json")
    assert rec["file"]==ar.stamp(f.with_suffix(".pt"))
    return rec,f


def get(home,i,t,k=MAIN,device="cuda"):
    d,f=verify(home,i,t,k)
    return restore(Choice(k),f,t,device),d


def train(home,i):
    opts=dict(factory=Choice,loss_fn=loss,lr=RATE,batch=128)
    draws=set()
    for t in TICKS:
        root=dest(home,i,t)
        root.mkdir(parents=True,exist_ok=True)
        data,proof=labels(home,i,t)
        ar.put(root/"source.json",proof)
        fit(MAIN,data,SEED+7101,limit=4.,steps=128,**opts)
        for k in (MAIN,*sequence(NAMES[1:],i)):
            purge()
            f=root/(k+".json")
            if not f.exists():
                net,s,w=fit(k,data,SEED+i,limit=LIMIT,steps=STEPS,**opts)
                ar.put(f,dict(key=proof["key"],proof=proof["proof"],stats=s,
                       file=snapshot(f.with_suffix(".pt"),w)))
                del net,w
            d,_=verify(home,i,t,k)
            draws.add(d["stats"]["draw"])
            assert len(draws)==1
            print("complete",i,t,k,d["stats"]["used"],flush=True)
        del data
        purge()


if __name__=="__main__":
    task,i,root=sys.argv[1:]
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    assert task in (FIT,STORE)
    (train if task==FIT else build)(Path(root),int(i))
    print("end",i,flush=True)
