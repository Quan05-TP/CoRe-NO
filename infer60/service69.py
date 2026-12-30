"""H69 compute audit on resident artificial tensors and the actual checkpoints.

The purchase stage returns an action. Every reader is separately benchmarked
at the same preassigned action on that GPU, not on a favorable outcome or
a batched replay of all six layouts. Costs exclude sensor and network delay.
"""
from collections import defaultdict
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from . import book69 as b,response69 as read,innovation69 as rule,secant69
from .book69 import ar,table,design,meta,data
from .deploycost68 import profile,distribution,COUNT
from .report69 import archive
from .fit import sequence

RUN="serving69a"
READERS=("MeanShell","Gradient","SelfScale","MaskedFNO","ScoreField","Recenter")
HEADS=("NoHistory","ResidualMLP","RidgeStack","Transport")
POLICIES=("Innovation","ActionMLP","PilotMLP","NoResidual")
BATCH=(1,32)
REUSE=(1,10,14)


def decision(net,g,x,y,pilot,cheap):
    if cheap:
        feat=rule.pilot(pilot)[-1]
        code=torch.full_like(feat[:,:,:1],float(g==14))
        zero=feat.new_zeros((*feat.shape[:2],rule.FEATURES-38))
        v=torch.cat((feat,code,zero),-1)
    else:v=rule.explain(g,x,y,pilot)
    return net.scores(v.flatten(0,1)).argmax(-1)


def predict(name,bases,models,g,a,x,y,q,cheap):
    if name.startswith("Fit"):return read.forward(bases[name[3:]],q,g,a)[0]
    p,z=read.forward(bases[meta.BASE],q,g,a)
    if cheap:
        u,*_,info=secant69.basis(g,a,q)
        n=q.shape[0]*q.shape[1]
        inputs=b.adapt.package(z.reshape(n,77),p.reshape(n,16),u.reshape(n,1),
                  info.reshape(n,10),q.new_zeros((n,31)),q.new_zeros((n,7,16)))
    else:inputs,u=design.estimate(g,a,x[:,:,a],y,q,z,p)
    return design.use(models[name],inputs,u,p)[0]


@torch.no_grad()
def measure(slot,bases,heads,policies,device,batches=BATCH,reuse=REUSE,reps=COUNT):
    records=[]
    for g in b.GAPS:
        for n in batches:
            nscalar=b.inherited.prices(b.PANELS[0],g)["unique_history"]
            history=torch.randn(n,nscalar,device=device)
            x,y=data.gather(history,g)
            for j in reuse:
                a=slot%6
                q=torch.randn(n,j,75,device=device)
                pilot=q[:,:,:27].contiguous()
                def timed(kind,name,f):
                    costs=profile(f,device,reps)
                    records.append(dict(slot=slot,gap=g,holes=n,queries=j,
                        layout=a,kind=kind,name=name,**costs))
                for k in sequence(tuple(policies),slot):
                    fn=lambda:decision(policies[k],g,x,y,pilot,k=="PilotMLP")
                    vals=fn()
                    assert vals.shape==(n*j,) and ((vals>=0)&(vals<6)).all()
                    if k=="PilotMLP":
                        full=decision(policies[k],g,x,y,pilot,False)
                        assert torch.equal(vals,full)
                    timed("policy",k,fn)
                for k in sequence(tuple("Fit"+r for r in bases)+tuple(heads),slot):
                    fn=lambda:predict(k,bases,heads,g,a,x,y,q,k=="NoHistory")
                    v=fn()
                    assert v.shape==(n,j,16) and torch.isfinite(v).all()
                    if k=="NoHistory":
                        full=predict(k,bases,heads,g,a,x,y,q,False)
                        torch.testing.assert_close(v,full)
                    timed("reader",k,fn)
                print("serving",slot,g,n,j,len(records),flush=True)
    return records


def summary(records,slots,conditions,reps):
    detail=[]
    groups=defaultdict(list)
    for r in records:
        v=r["ms"]
        assert len(v)==reps and min(v)>0.
        cost=np.median(v)/(r["holes"]*r["queries"])
        group=tuple(r[k]for k in ("gap","holes","queries","kind","name"))
        groups[group].append(cost)
        detail.append(dict(**{k:v for k,v in r.items()if k!="ms"},
                           **distribution(v),ms_per_query=cost))
    out=[]
    for (g,n,j,kind,k),v in sorted(groups.items()):
        assert len(v)==slots and np.isfinite(v).all()
        out.append(dict(gap=g,holes=n,queries=j,kind=kind,name=k,**distribution(v)))
    assert len(out)==conditions*(len(HEADS)+len(READERS)+len(POLICIES))
    return detail,out


def run(home,slot):
    assert slot in b.SLOTS and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    path=home/RUN/(str(slot)+".json")
    weights=b.hashes(b.receipts(home,slot))
    if path.exists():
        assert ar.get(path)["weights"]==weights
        return
    tick="time"
    policies={k:design.get(home,slot,tick,k)[0]for k in POLICIES}
    bases={k:b.bank.get(home,slot,k,tick)[0]for k in READERS}
    heads={k:meta.get(home,slot,k,tick)[0]for k in HEADS}
    torch.manual_seed(693650+slot)
    rows=measure(slot,bases,heads,policies,"cuda")
    ar.put(path,dict(slot=slot,weights=weights,tick=tick,gpu=torch.cuda.get_device_name(),
                     torch=str(torch.__version__),records=rows))


def collect(home,report_dir="service69a",prefix="latency69_"):
    records=[]
    hashes={}
    for slot in b.SLOTS:
        path=home/RUN/(str(slot)+".json")
        d=ar.get(path)
        assert d["weights"]==b.hashes(b.receipts(home,slot))
        assert d["slot"]==slot and d["tick"]=="time" and "A800"in d["gpu"]
        hashes[slot]=ar.stamp(path)
        records.extend(d["records"])
    detail,agg=summary(records,8,len(b.GAPS)*len(BATCH)*len(REUSE),COUNT)
    dst=home/report_dir
    dst.mkdir(exist_ok=True)
    table(dst/"measured.csv",detail)
    table(dst/"amortized.csv",agg)
    ar.put(dst/"proof.json",dict(runs=hashes,repetitions=COUNT,device="A800",
                units="ms for measured batch, ms per query for amortized",resident=True,
                tick="time",layouts="slot modulo six",caching=False))
    for r in agg:
        if r["gap"]==14 and r["holes"]==32 and r["queries"]==14:
            print(r["name"],round(r["median_ms"],5))
    archive(home,dst,["measured.csv","amortized.csv","proof.json"],prefix)


if __name__=="__main__":
    configure()
    job,slot,home=sys.argv[1:]
    if job=="collect":collect(Path(home))
    else:
        assert job==RUN
        run(Path(home),int(slot))
        print("end",slot,flush=True)
