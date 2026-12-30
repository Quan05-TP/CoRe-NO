"""Isolated A800 benchmark, with prices identical to the task.

Use synthetic resident histories. Compare one fixed layout at a time.
NoPast uses a mathematically equivalent fast path with no past reads.
"""
from collections import defaultdict
from pathlib import Path
import sys
import torch
import numpy as np
from reach53.budget import configure
from . import book70 as b,decision70 as rule,exterior70 as ex
from .book70 import ar,table,ask as design,meta,data
from .deploycost68 import profile,distribution,COUNT
from .report69 import archive
from .fit import sequence

RUN="serving70b"
READERS=("MeanShell","Gradient","SelfScale","MaskedFNO","ScoreField","Recenter")
HEADS=("NoPast","Direct","RawMLP","Tangent","NoSlope","NoField","AKR")
POLICIES=("RegretField","Selection","DirectCost","PilotMLP","NoProxy")
BATCH=(1,32)
REUSE=(1,9,22)


def decision(net,g,x,y,pilot,base,cheap):
    if cheap:
        feat=rule.old.pilot(pilot)[-1]
        code=torch.full_like(feat[:,:,:1],float(g==14))
        zero=feat.new_zeros((*feat.shape[:2],rule.FEATURES-38))
        v=torch.cat((feat,code,zero),-1).clamp(-12.,12.)
    else:v=rule.explain(g,x,y,pilot,base)
    return net.scores(v.flatten(0,1)).argmax(-1)


def fast(base,g,a,q):
    p=ex.packets(base,q,g,a)
    u,_,_,ctx=ex.features(q,g,a)
    z=torch.zeros_like(p)
    bank=torch.stack((p,z,ex.krige(q,g,a),z,z),-2)/u.unsqueeze(-2)
    dim=(torch.arange(12,device=q.device)==a+6*int(g==14)).to(q).expand(*q.shape[:-1],12)
    def gram(v):return (ex.dot(v,v)/16.).flatten(-2)
    info=torch.cat((dim,ctx,gram(bank),gram(ex.ctr(bank))),-1).asinh().clamp(-12.,12.)
    empty=info.new_zeros(*info.shape[:-1],ex.FEATURES-ex.STATIC)
    return torch.cat((info,empty,bank.flatten(-2)),-1),u


def predict(name,bases,models,g,a,x,y,q,cheap):
    if name.startswith("Num"):return ex.packets(bases[name[3:]],q,g,a)
    if name=="AKR":return ex.krige(q,g,a)
    base=bases[meta.BASE]
    if cheap:feature,scale=fast(base,g,a,q)
    else:feature,scale,_=ex.encode(g,a,x[:,:,a],y,q,base)
    z=models[name](feature.flatten(0,1))[0]
    return z.reshape(*q.shape[:2],16)*scale


@torch.no_grad()
def measure(slot,bases,heads,policies,device,batches=BATCH,reuse=REUSE,reps=COUNT):
    records=[]
    for g in b.GAPS:
        for n in batches:
            nscalar=b.prices("Cavity",g)["unique_history"]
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
                    fn=lambda:decision(policies[k],g,x,y,pilot,bases[meta.BASE],k in ("PilotMLP","NoProxy"))
                    vals=fn()
                    assert vals.shape==(n*j,) and ((vals>=0)&(vals<6)).all()
                    if k in ("PilotMLP","NoProxy"):
                        full=decision(policies[k],g,x,y,pilot,bases[meta.BASE],False)
                        assert torch.equal(vals,full)
                    timed("policy",k,fn)
                for k in sequence(tuple("Num"+r for r in bases)+tuple(heads)+('AKR',),slot):
                    fn=lambda:predict(k,bases,heads,g,a,x,y,q,k=="NoPast")
                    v=fn()
                    assert v.shape==(n,j,16) and torch.isfinite(v).all()
                    if k=="NoPast":
                        full=predict(k,bases,heads,g,a,x,y,q,False)
                        # History rows change batch size and may change float32 reduction order.
                        # Retain the maximum discrepancy for every fast path.
                        print("fast_check",slot,g,n,j,float((v-full).abs().max()),flush=True)
                        torch.testing.assert_close(v,full,rtol=3.e-5,atol=1.e-4)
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
    heads={k:meta.get(home,slot,k,tick)[0]for k in HEADS if k!="AKR"}
    torch.manual_seed(703650+slot)
    rows=measure(slot,bases,heads,policies,"cuda")
    ar.put(path,dict(slot=slot,weights=weights,tick=tick,gpu=torch.cuda.get_device_name(),
                     torch=str(torch.__version__),records=rows))


def collect(home,report_dir="service70a",prefix="latency70_"):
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
        if r["gap"]==14 and r["holes"]==32 and r["queries"]==9:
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
