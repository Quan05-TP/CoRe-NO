"""Predict marginal gain directions and the remaining uncertainty of each action."""
import sys
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from reach53.budget import configure,fit,purge,digest,clock
from reach53.schedule import snapshot,validate_record
from reach53.frontier_train import restore
from . import routing73 as r,build73 as data
from .fit import sequence
from .registry import ar,SLOTS,TICKS,table

HEADS=("Gain","Direct","NoRecord","NoLaw","NoWitness","Always","Free")
RULES=("Experiment","NoWitness","Pilot","Static","Direct","Pair","Forecast")
TASKS=("learn","decide")
STAGES=("signed73a","choice73a")
RATE=.00043
STEPS=12288
BUDGET=(28.,24.)
SEED=(7313081,7315011)
K=r.K
M=r.PAID
D=r.QINPUT


def norm(v):return (v.square().mean(-1)+1.e-18).sqrt()


def centered(v):return v-v.mean(-1,True)


def field_mask(kind):
    keep=torch.ones(M)
    cand=torch.ones(K)
    memory=keep[-r.MEMORY:]
    if kind in ("NoRecord","NoWitness"):
        memory.zero_()
    if kind=="NoRecord":
        cand[-1]=0.
    if kind=="NoLaw":
        cand[-2:]=0.
        keep[r.BASIC+r.CROSS:r.BASIC+r.CROSS+r.PHASE]=0.
        memory[:9*K].view(-1,K)[:,-2:]=0.
    grams=keep[r.BASIC:r.BASIC+r.CROSS].view(3,K,K)
    grams.mul_(cand[None,:,None]*cand[None,None,:])
    return keep,cand


class Gain(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in HEADS
        self.kind=kind
        keep,candidates=field_mask(kind)
        self.register_buffer("keep",keep)
        self.register_buffer("use",candidates)
        self.body=nn.Sequential(nn.Linear(M,192),nn.SiLU(),nn.Linear(192,128),
                          nn.SiLU(),nn.Linear(128,4*K+5))
        if kind=="Free":
            self.other=nn.Sequential(nn.Linear(K*16,96,bias=False),nn.Tanh(),
                                    nn.Linear(96,16,bias=False))

    def core(self,features):
        v=features[:,:M]*self.keep
        bank=features[:,M:].view(len(v),K,16)*self.use[None,:,None]
        logits=self.body(v)
        cot,conf,mix,shift=logits[:,:4*K].reshape(-1,4,K).unbind(1)
        strength,cert,helpful,step,base=logits[:,4*K:].unbind(1)
        anchor=bank[:,0]
        u=centered(bank)-centered(anchor[:,None])
        length=norm(u)
        unit=norm(centered(bank)).mean(1,True)+.01
        slope=cot.tanh()
        # Approximate risk of a directed step off the anchor. Costs
        # are encoded in units of the typical proposed change.
        value=(length/unit).clamp_max(6.)
        score=mix+2.*slope-.5*value
        if self.kind=="Direct":score=mix
        prob=(score+(self.use-1.)*10000.).softmax(1)
        delta=(prob[:,:,None]*u).sum(1)
        a=(.87+.44*strength).clamp(0.,1.35)
        if self.kind=="Always":a=a*0.+1.
        z=anchor+a[:,None]*delta
        if self.kind=="Free":z=anchor+centered(self.other(bank.flatten(1)))
        # Common block mean is inherited from H53 by design.
        return z,anchor,bank,delta,prob,a,conf,shift,slope,cert,helpful,step,base

    def forward(self,x):
        z,_,_,_,prob,a,conf,_,_,cert,better,step,base=self.core(x)
        return z,torch.cat((prob,a[:,None],conf.sigmoid(),
                     torch.stack((cert.sigmoid(),better.sigmoid(),step.sigmoid(),base.sigmoid()),1)),1)


def learn(net,rows,weight=.36):
    out,anchor,bank,delta,prob,a,conf,shift,slope,cert,better,step,base=net.core(rows[:,:r.INPUT])
    truth=rows[:,r.INPUT:]
    pred=norm(centered(truth-out))
    with torch.no_grad():
        zero=norm(centered(truth))
        err=centered(truth-anchor)
        init=norm(err)
        direction=centered(bank-anchor[:,None])
        candidate=norm(centered(truth[:,None]-bank))
        angle=(direction*err[:,None]).mean(-1)/((norm(direction)+.00001)*(init[:,None]+.00001))
        margin=(init[:,None]-candidate)/(init[:,None]+.025)
        kinds=torch.stack((pred<zero,pred<init,(delta*err).mean(-1)>0.,init<zero),1).float()
        # Do not let near-zero target realizations dominate fitting. Use the
        # paid scale for moderate samples and clip the influence of outliers.
        den=.038+.20*zero+.045*norm(truth)
        den=den.clamp_min(.002)
    logits=torch.stack((cert,better,step,base),1)
    loss_main=(pred/den).mean()
    aux=F.binary_cross_entropy_with_logits(logits,kinds)
    since=F.binary_cross_entropy_with_logits(conf,(candidate<init[:,None]).float(),reduction="none")
    score=since+.55*(slope-angle).square()+.33*(shift-margin.clamp(-2.,1.)).square()
    if net.kind=="Direct":score=score*0.
    return loss_main+.17*aux+.18*(score*net.use).mean()


class Experiment(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in RULES
        self.kind=kind
        visible=torch.ones(D)
        if kind=="Static":visible[:14]=0.
        if kind in ("Pilot","Static"):visible[r.QBASE:]=0.
        if kind=="NoWitness":visible[r.QBASE+r.QK:-4]=0.
        if kind=="Direct":
            visible[r.QBASE:r.QBASE+r.QK]=0.
            visible[-4:]=0.
        self.register_buffer("visible",visible)
        self.shared=nn.Sequential(nn.Linear(D,144),nn.SiLU(),nn.Linear(144,80),nn.SiLU())
        self.comparison=nn.Sequential(nn.Linear(80*3,96),nn.SiLU(),nn.Linear(96,4))

    def forward(self,row):
        v=row.view(-1,6,D)*self.visible
        p=self.shared(v)
        u=p.mean(1,True)
        value=self.comparison(torch.cat((p,p-u,u.expand_as(p)),2))
        total,scale,logit,win=value.unbind(-1)
        risk=centered(total)
        if self.kind=="Pair":risk=-centered(logit)
        if self.kind=="Forecast":risk=centered(scale)
        return risk,value


def decide(net,row,weight=.36):
    _,p=net(row[:,:6*D])
    loss=row[:,6*D:]
    y=centered(loss)
    delta,absolute,order,best=p.unbind(-1)
    main=F.smooth_l1_loss(centered(delta),y,beta=.55)
    values=F.smooth_l1_loss(absolute,loss,beta=.55)
    pairs=order[:,:,None]-order[:,None,:]
    truth=loss[:,None,:]-loss[:,:,None]
    soft=(2.*truth).sigmoid()
    ranking=F.binary_cross_entropy_with_logits(pairs,soft)
    probability=F.cross_entropy(best,loss.argmin(1))
    return main+.16*values+.16*ranking+.06*probability


def folder(home,i,t,role):
    return home/STAGES[TASKS.index(role)]/t/str(i)


def verify(home,i,t,role,kind):
    j=TASKS.index(role)
    d=folder(home,i,t,role)
    f=d/(kind+".json")
    doc=ar.get(f)
    validate_record(doc,kind,SEED[j]+i,RATE,BUDGET[j],STEPS)
    assert ar.stamp(f.with_suffix(".pt"))==doc["file"]
    rec=ar.get(d/"source.json")
    assert rec["train"]==doc["train"]and rec["proof"]==ar.stamp(data.file(home,i,role)/"proof.json")
    if role=="decide":assert rec["head"]==verify(home,i,t,"learn",HEADS[0])[0]["file"]
    return doc,f


def get(home,i,t,role,kind,device="cuda"):
    doc,f=verify(home,i,t,role,kind)
    factory=Gain if role=="learn"else Experiment
    return restore(factory(kind),f,t,device),doc


@torch.no_grad()
def labels(z,reader):
    a=z[:,:,:D].flatten(1)
    b=z[:,:,D:D+r.INPUT]
    y=z[:,:,D+r.INPUT:-1]
    scale=z[:,:,-1]
    f=reader(b.flatten(0,1))[0].view_as(y)
    # Ratio of totals within a case has one common denominator. The loss
    # target across actions is in shared pilot units, not divided by Y.
    loss=norm(centered(y-f))*scale
    x=(loss/.085).clamp_max(50.)
    return torch.cat((a,x),1)


def training(home,i,t,role):
    begin=clock("cuda")
    meta=dict(proof=ar.stamp(data.file(home,i,role)/"proof.json"),slot=i,clock=t)
    if role=="learn":
        rows=torch.cat(list(data.load(home,i,t,role)))
        assert rows.shape==(data.sim.COUNT,r.INPUT+16)
    else:
        net,d=get(home,i,t,"learn",HEADS[0])
        meta["head"]=d["file"]
        rows=torch.cat([labels(z,net)for z in data.load(home,i,t,role)])
        assert rows.shape==(data.sim.COUNT,6*(D+1))
    assert rows.isfinite().all()
    meta.update(train=digest(rows))
    print("source",i,t,role,len(rows),clock("cuda")-begin,flush=True)
    return rows,meta


def run(home,i,role):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    j=TASKS.index(role)
    names=(HEADS,RULES)[j]
    opts=dict(factory=(Gain,Experiment)[j],loss_fn=(learn,decide)[j],lr=RATE,batch=128)
    draws=set()
    for t in TICKS:
        root=folder(home,i,t,role)
        root.mkdir(parents=True,exist_ok=True)
        rows,info=training(home,i,t,role)
        ar.put(root/"source.json",info)
        fit(names[0],rows,SEED[j]+501,limit=1.5,steps=128,**opts)
        for name in (names[0],*sequence(names[1:],i)):
            purge()
            f=root/(name+".json")
            if not f.exists():
                net,s,w=fit(name,rows,SEED[j]+i,limit=BUDGET[j],steps=STEPS,**opts)
                ar.put(f,dict(train=info["train"],stats=s,file=snapshot(f.with_suffix(".pt"),w)))
                del net,w
            d,_=verify(home,i,t,role,name)
            draws.add(d["stats"]["draw"])
            assert len(draws)==1
            print("complete",i,t,name,d["stats"]["used"],flush=True)
        del rows
        purge()
    print("end",i,flush=True)


if __name__=="__main__":
    stage,i,path=sys.argv[1:]
    run(Path(path),int(i),TASKS[STAGES.index(stage)])
