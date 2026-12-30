"""Matched learning of signed response components and conditional action value."""
from pathlib import Path
import sys,torch,numpy as np
from torch import nn
from torch.nn import functional as F
from reach53.budget import configure,fit,purge,digest,clock
from reach53.schedule import snapshot,validate_record
from reach53.frontier_train import restore
from . import path74 as p,feature74 as features,source74 as sim
from .fit import sequence
from .registry import ar,SLOTS,TICKS,table

MODELS=("Signed","Convex","NoHistory","NoLine","NoPhase","NoWitness","NoAnchor","Unit")
ACTIONS=("Value","Pilot","Fixed","NoLine","NoPhase","Expected")
ITERS=12288
RATE=.00043
LIMIT=(27.,22.)
SEED=(7430090,7430190)
STAGE=("reader74a","policy74a")
K=p.K
A=p.CODE+p.PUBLIC


def mask(kind):
    live=torch.ones(K)
    if kind=="NoHistory":live[3:8]=0.
    if kind=="NoLine":live[6:]=0.
    if kind=="NoPhase":live[4:7]=0.
    if kind=="NoAnchor":live[[0,5]]=0.
    keep=torch.ones(p.AFTER)
    keep[A:A+7*K]=live.repeat(7)
    keep[p.BEFORE:p.BEFORE+K*K]=(live[:,None]*live).flatten()
    if kind in ("NoWitness","NoHistory","Pilot"):keep[A:p.BEFORE]=0.
    if kind=="Fixed":keep[p.CODE:p.BEFORE]=0.
    if kind=="NoLine":
        keep[A+7*K+5:A+7*K+7]=0.
        keep[-2:]=0.
    return keep,live


def contrast(x):return x-x.mean(-1,True)


def rms(x):return (x.square().mean(-1)+1.e-18).sqrt()


def axes(y):
    z=contrast(y).unflatten(-1,(4,4))
    i=z.mean(-1,True).expand_as(z)
    j=z.mean(-2,True).expand_as(z)
    return torch.stack((i,j,z-i-j),1).flatten(-2)


class Signed(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in MODELS
        self.name=name
        keep,live=mask(name)
        self.register_buffer("keep",keep)
        self.register_buffer("live",live)
        self.phi=nn.Sequential(nn.Linear(p.AFTER,192),nn.LayerNorm(192),nn.SiLU(),
                    nn.Linear(192,192),nn.SiLU(),nn.Linear(192,4*3*K+4))

    def forward(self,x):
        n=len(x)
        cand=x[:,p.AFTER:].reshape(n,K,16)*self.live[:,None]
        z=self.phi(x[:,:p.AFTER]*self.keep)
        score,sign,quality,margin=z[:,:-4].view(n,4,3,K).unbind(1)
        if self.name=="Unit":
            score=score.mean(1,True).expand_as(score)
            sign=sign.mean(1,True).expand_as(sign)
        prob=score.masked_fill(self.live==0,-1.e8).softmax(-1)
        signed=prob*(1.65*sign.tanh())
        if self.name=="Convex":signed=prob
        components=axes(cand)
        est=(components*signed[...,None]).sum(2).sum(1)
        return est,z[:,-4:],quality,margin,signed


def loss(net,rows,weight=.36):
    y=rows[:,-16:]
    x=rows[:,:-16]
    field,conf,quality,margin,signed=net(x)
    cand=x[:,p.AFTER:].view(-1,K,16)
    err=rms(y-field)
    base=rms(y-cand[:,0])
    floor=rms(y)
    labels=torch.stack((err<floor,err<base,base<floor,err<.75*floor),-1).float()
    actual=axes(y.unsqueeze(1))
    other=axes(cand)
    scale=rms(actual)
    gain=((scale-rms(actual-other))/(scale+.03)).clamp(-2.,1.)
    win=(gain>0.).float()
    aux=F.binary_cross_entropy_with_logits(quality,win,reduction="none")+(margin-gain).square()
    if net.name=="NoAnchor":
        labels[:,1:3]=0.
    # Per-packet normalization in observed units; no target-dependent
    # normalization or scoring of predictions at deployment.
    return (err/(.035+.16*floor)).mean()+.10*(aux*net.live).mean()+.14*F.binary_cross_entropy_with_logits(conf,labels)


class Value(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        assert name in ACTIONS
        self.register_buffer("use",mask(name)[0][:p.BEFORE])
        self.base=nn.Sequential(nn.Linear(p.BEFORE,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(192,112),nn.SiLU(),nn.Linear(112,5))

    def forward(self,x):
        z=self.base(x.view(-1,3,p.BEFORE)*self.use)
        summary=z.mean(1,True)
        out=self.head(torch.cat([z,z-summary],-1))
        delta,level,win,top,hit=out.unbind(-1)
        q=level if self.name=="Expected"else delta
        return contrast(q),out


def decide(net,rows,weight=.36):
    y=rows[:,-4:-1]
    _,v=net(rows[:,:-4])
    delta,level,win,top,hit=v.unbind(-1)
    target=contrast(y)
    main=F.smooth_l1_loss(contrast(delta),target,beta=.4)
    err=F.smooth_l1_loss(level,y,beta=.4)
    pair=F.binary_cross_entropy_with_logits(win[:,:,None]-win[:,None,:],
                                   ((y[:,None,:]-y[:,:,None])*2.).sigmoid())
    rank=F.cross_entropy(top,y.argmin(-1))
    confidence=F.binary_cross_entropy_with_logits(hit,(y<rows[:,-1:]).float())
    return main+.22*err+.11*pair+.05*rank+.08*confidence


def folder(home,i,t,role):return home/STAGE[role]/t/str(i)


def verify(home,i,t,role,name):
    root=folder(home,i,t,role)
    f=root/(name+".json")
    card=ar.get(f)
    validate_record(card,name,SEED[role]+i,RATE,LIMIT[role],ITERS)
    assert ar.stamp(f.with_suffix(".pt"))==card["file"]
    src=ar.get(root/"source.json")
    proof=features.folder(home,i,sim.ROLES[role],t)/"proof.json"
    assert src["train"]==card["train"]and src["proof"]==ar.stamp(proof)
    if role:assert src["reader"]==verify(home,i,t,0,MODELS[0])[0]["file"]
    return card,f


def get(home,i,t,role,name,device="cuda"):
    d,f=verify(home,i,t,role,name)
    net=(Signed,Value)[role](name)
    return restore(net,f,t,device),d


@torch.no_grad()
def build(home,i,t,role):
    key=sim.ROLES[role]
    before=clock("cuda")
    full=features.load(home,i,key,t)
    proof=ar.stamp(features.folder(home,i,key,t)/"proof.json")
    src=dict(proof=proof,slot=i,tick=t)
    if not role:
        # Common draw per example. Never couple the control targets
        # from the second stream to the training of this regressor.
        rng=torch.Generator(device="cuda").manual_seed(7470300+i)
        choose=torch.randint(3,(len(full),),device="cuda",generator=rng)
        z=full[torch.arange(len(full),device="cuda"),choose,:-1]
    else:
        model,card=get(home,i,t,0,MODELS[0])
        src["reader"]=card["file"]
        lab=full[:,:,-17:-1]
        unit=full[:,:,-1]
        rows=full[:,:,:p.TOTAL].flatten(0,1)
        y=torch.cat([model(u)[0]for u in rows.split(2048)]).view_as(lab)
        err=rms(y-lab)*unit
        base=(rms(lab)*unit).mean(1,True)
        z=torch.cat((full[:,:,:p.BEFORE].flatten(1),(err/.09).clamp_max(50.),
                  (base/.09).clamp_max(50.)),-1)
    assert z.isfinite().all()
    src.update(train=digest(z),n=len(z))
    print("ready",i,t,role,len(z),clock("cuda")-before,flush=True)
    return z,src


def check(role,z,names,cls,fun):
    for name in names:
        net=cls(name).to(z.device)
        loss0=fun(net,z[:128])
        loss0.backward()
        assert torch.isfinite(loss0)and all(w.grad is not None and w.grad.isfinite().all()for w in net.parameters())
        with torch.no_grad():
            if role:
                actual=z[:16,:-4].view(16,3,p.BEFORE)
                alt=torch.where(net.use==0,torch.ones_like(actual)*2.,actual)
            else:
                actual=z[:16,:-16]
                valid=torch.cat((net.keep,net.live.repeat_interleave(16)))
                alt=torch.where(valid==0,torch.ones_like(actual)*2.,actual)
            torch.testing.assert_close(net(actual)[0],net(alt)[0])
            if not role:
                rev=actual.clone()
                rev[:,p.AFTER:]*=-1.
                torch.testing.assert_close(net(actual)[0],-net(rev)[0])


def run(home,i,role):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    names=(MODELS,ACTIONS)[role]
    factory=(Signed,Value)[role]
    fun=(loss,decide)[role]
    opts=dict(factory=factory,loss_fn=fun,batch=128,lr=RATE)
    for t in TICKS:
        base=folder(home,i,t,role)
        z,meta=build(home,i,t,role)
        ar.put(base/"source.json",meta)
        check(role,z,names,factory,fun)
        fit(names[0],z,SEED[role]+500,steps=128,limit=5.,**opts)
        draws=set()
        for name in (names[0],*sequence(names[1:],i)):
            f=base/(name+".json")
            if not f.exists():
                purge()
                model,stats,states=fit(name,z,SEED[role]+i,steps=ITERS,limit=LIMIT[role],**opts)
                file=snapshot(f.with_suffix(".pt"),states)
                ar.put(f,dict(file=file,train=meta["train"],stats=stats))
                del model,states
            facts,_=verify(home,i,t,role,name)
            draws.add(facts["stats"]["draw"])
            assert len(draws)==1
            print("complete",i,t,role,name,facts["stats"]["used"],flush=True)
        del z
        purge()
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    run(Path(path),int(i),STAGE.index(job))
