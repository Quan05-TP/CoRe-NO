"""Learn when exterior extrapolators transfer, using disjoint synthetic streams."""
from pathlib import Path
import sys,torch,numpy as np
from torch import nn
from torch.nn import functional as F
from reach53.budget import configure,fit,purge,digest,clock
from reach53.schedule import snapshot,validate_record
from reach53.frontier_train import restore
from . import feature78 as p,feature78 as features,source74 as sim
from .fit import sequence
from .registry import ar,SLOTS,TICKS,table

MODELS=("Impulse","NoOperator","NoBlocks","EqualGate")
ACTIONS=("Marginal","NoProxy","NoResponse","Plain78")
ITERS=12288
RATE=.00043
LIMIT=(27.,22.)
SEED=(7430090,7430190)
STAGE=("reader78a","policy78a")
K=p.K


def mask(kind):
    live=torch.ones(K)
    keep=torch.ones(p.AFTER)
    # Burn the same input dimensions even for ablations. Hide not only
    # the residual predictions but their inner products and diagnostics.
    if kind in ("NoOperator","NoResponse"):
        live[7:12]=0.
        keep[p.old.BEFORE+4:p.BEFORE]=0.
        keep[p.BEFORE+12:p.BEFORE+16]=0.
        keep[p.BEFORE+16:p.BEFORE+16+2*K]=live.repeat(2)
        keep[-K*K:]=(live[:,None]*live).flatten()
    if kind in ("NoBlocks","NoProxy"):
        keep[16:18]=0.
        keep[21:p.BEFORE]=0.
    if kind=="Plain78":keep[4:]=0.
    return keep,live


def contrast(x):return x-x.mean(-1,True)


def rms(x):return (x.square().mean(-1)+1.e-18).sqrt()


class Signed(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in MODELS
        self.name=name
        keep,live=mask(name)
        self.register_buffer("keep",keep)
        self.register_buffer("live",live)
        self.phi=nn.Sequential(nn.Linear(p.AFTER,192),nn.LayerNorm(192),nn.SiLU(),
                    nn.Linear(192,192),nn.SiLU(),nn.Linear(192,2*K+4))

    def forward(self,x):
        n=len(x)
        cand=x[:,p.AFTER:].reshape(n,K,16)*self.live[:,None]
        z=self.phi(x[:,:p.AFTER]*self.keep)
        score=z[:,:2*K].reshape(n,2,K)
        if self.name=="EqualGate":score=score.mean(1,True).expand_as(score)
        wc,wd=score.masked_fill(self.live==0,-1.e8).softmax(-1).unbind(1)
        u=cand.mean(-1)
        est=(wc[...,None]*(cand-u[...,None])).sum(1)+(wd*u).sum(1,True)
        return est,z[:,-4:]


def loss(net,rows,weight=.36):
    y=rows[:,-16:]
    x=rows[:,:-16]
    field,conf=net(x)
    cand=x[:,p.AFTER:].reshape(-1,K,16)
    err=rms(contrast(y-field))
    base=rms(contrast(y-cand[:,-1]))
    floor=rms(contrast(y))
    full=rms(y-field)
    labels=torch.stack((err<floor,err<base,full<rms(y),err<.75*floor),-1).float()
    return ((err/(.035+.16*floor)).mean()+.45*(full/(.08+.16*rms(y))).mean()
            +.14*F.binary_cross_entropy_with_logits(conf,labels))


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
        q=delta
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
    benefit=(torch.softmax(-contrast(delta)*3.,-1)*target).sum(1).mean()
    return main+.22*err+.11*pair+.05*rank+.08*confidence+.14*benefit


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
        err=rms(contrast(y-lab))*unit
        base=(rms(contrast(lab))*unit).mean(1,True)
        # Convert packet-unit errors to pilot units with the same positive scale for all layouts.
        denom=.06+.22*base
        z=torch.cat((full[:,:,:p.BEFORE].flatten(1),(err/denom).clamp_max(50.),
                  (base/denom).clamp_max(50.)),-1)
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
