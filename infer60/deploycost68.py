"""Pure serving benchmarks on random data. No target archive or outcome is read.

Use the H68 source-only checkpoints on one idle A800 per lane. Record
amortization for one or 32 independent holes. Time both a single trained
predictor and, separately, the reference CPU bundles on one CPU thread.
"""
from collections import defaultdict
from pathlib import Path
import io,sys,zipfile
import numpy as np
import torch
from reach53.aperture import design,make_packet
from reach53.budget import configure,clock
from reach53.horizon_forecast import kernels,traces
from . import serve68,learn68,match68
from .test_serve68 import fixture,verify
from .orders import initial
from .support68 import make_support
from .registry import ar,table
from .ledger62 import units
from .fit import sequence

RUN="serving68a"
READERS=("ScoreField","MeanShell","Gradient","CrossFace","Recenter","MaskedFNO","Senseiver","SHRED","DeepONet")
POLICIES=("RegimeValue","MarginalValue","Direct","Regret","BayesValue")
GROUPS=(1,32)
FREQ=(1,4,14,28,100)
COLD=("DecisionFit","ReadFit")
WARM=("DecisionAdapter","ReadAdapter")
COUNT=17
RERUN=5
PACK="ScoreField"
FIRST="RegimeValue"


def profile(fn,device,reps):
    def measure():
        start=clock(device)
        result=fn()
        return 1000*(clock(device)-start),result
    for _ in range(3 if reps==COUNT else 1):measure()
    if device=="cuda":
        baseline=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    ms=[]
    for _ in range(reps):
        v,out=measure()
        ms.append(v)
        del out
    memory=torch.cuda.max_memory_allocated()-baseline if device=="cuda"else 0
    assert min(ms)>0. and np.isfinite(ms).all()
    return dict(ms=ms,peak=int(memory))


def artificial(n,g,j,device):
    plans=design(g)
    x,y,_=fixture(g,n,device)
    x=x.float()
    ph,sh=make_support(x.cpu().numpy(),g)
    v=torch.randn((n,75),device=device).cpu().numpy()
    pq,sq=units(v)
    pp=initial(units(v[:,:27])[0],g)
    payload=make_packet(pq,j,g,np.ones(len(v)))
    def tensor(z):return torch.from_numpy(z).to(device)
    return (plans,x.double(),y,tensor(ph),tensor(sh),tensor(v).double()[:,None],
            tensor(payload),tensor(sq),tensor(pp))


def configure_geometry(model,g):
    if callable(getattr(model,"geometry",None)):model.geometry(g,None)


@torch.no_grad()
def measure(slot,readers,deciders,device,sizes=GROUPS):
    output=[]
    for g in (14,4):
        for name,net in [*readers.items(),*deciders.items()]:configure_geometry(net,g)
        for n in sizes:
            # Rotate the same purchased layout for all methods on each lane.
            j=slot%6
            plans,x,y,ph,sh,q,payload,sq,pp=artificial(n,g,j,device)
            def timeit(name,part,fn,resident=device):
                repeats=RERUN if part in COLD or part=="HistoryAnchor" else COUNT
                cost=profile(fn,resident,repeats)
                output.append(dict(slot=slot,gap=g,batch=n,action=j,device=resident,
                                   name=name,part=part,**cost))
            def anchor(net):
                v=torch.stack([torch.cat([net(batch) for batch in ph[:,a].contiguous().split(256)])
                               for a in range(6)],1)
                return (v*sh).reshape(n,32,6,16)
            def read(net):return (net(payload)*sq)[:,None]
            for name in sequence(tuple(readers),slot):
                net=readers[name]
                out=read(net)
                assert out.shape==(n,1,16) and torch.isfinite(out).all()
                timeit(name,"PacketReader",lambda:read(net))
                timeit(name,"HistoryAnchor",lambda:anchor(net))
            for name in sequence(tuple(deciders),slot):
                net=deciders[name]
                f=lambda:net.scores(pp)[0].argmax(-1)
                assert f().shape==(n,)
                timeit(name,"PacketDecision",f)
            a=anchor(readers[PACK])
            b=read(readers[PACK])
            prior=deciders[FIRST].scores(pp)[0].double()[:,None,:]
            assert torch.isfinite(a).all() and torch.isfinite(prior).all()
            def decisions():return serve68.Decision(plans,x,y,a)
            def responses():return [serve68.Cached(z,x[:,:,k],y,a[:,:,k])for k,z in enumerate(plans)]
            policy=decisions()
            decoders=responses()
            def pick():return policy.choose(q[:,:,:27],prior)
            def value():return decoders[j].read(q,b)
            assert torch.isfinite(pick()[1]).all() and torch.isfinite(value()).all()
            for part,fn in zip(COLD+WARM,(decisions,responses,pick,value)):
                timeit(PACK,part,fn)
            # The CPU implementations compute multiple variants jointly.
            # Do not attribute bundle time to an individual solver.
            v=payload[:,:75].cpu().numpy().astype("d")
            timeit("Trace+TraceJ0","Bundle",lambda:traces(v,plans[j]),"cpu")
            timeit("KernelFamily","Bundle",lambda:kernels(v,plans[j]),"cpu")
            print("latency",slot,g,n,len(output),flush=True)
    return output


def distribution(values):
    x=np.asarray(values)
    q1,q2,q3=np.percentile(x,[25,50,75])
    return dict(min_ms=float(x.min()),q25_ms=float(q1),median_ms=float(q2),q75_ms=float(q3),
                max_ms=float(x.max()))


def summaries(records):
    by=defaultdict(list)
    costs=defaultdict(dict)
    rows=[]
    for r in records:
        g,n,s=r["gap"],r["batch"],r["slot"]
        assert len(r["ms"])==(RERUN if r["part"] in COLD+("HistoryAnchor",)else COUNT)
        name,part=r["name"],r["part"]
        med=float(np.median(r["ms"]))
        assert (name,part)not in costs[g,n,s]
        costs[g,n,s][name,part]=med
        by[(g,n,r["device"],name,part)].append(med)
        rows.append(dict(**{k:v for k,v in r.items()if k!="ms"},**distribution(r["ms"])))
    groups=[]
    for (g,n,dev,name,part),v in sorted(by.items()):
        assert len(v)==8
        groups.append(dict(gap=g,batch=n,device=dev,name=name,part=part,**distribution(v)))
    totals=defaultdict(list)
    for (g,n,s),d in sorted(costs.items()):
        packet=d[PACK,"PacketReader"]+d[FIRST,"PacketDecision"]
        first=d[PACK,"HistoryAnchor"]+sum(d[PACK,k]for k in COLD)
        warm=packet+sum(d[PACK,k]for k in WARM)
        for j in FREQ:
            for name,v in (("Packet",packet),("History",warm+first/j)):
                totals[g,n,j,name].append(v/n)
    amortized=[]
    for (g,n,j,name),v in sorted(totals.items()):
        assert len(v)==8
        amortized.append(dict(gap=g,batch=n,reuses=j,name=name,**distribution(v)))
    assert len(costs)==2*len(GROUPS)*8
    return rows,groups,amortized


def collect(home):
    d=home/RUN
    logs=[ar.get(d/(str(s)+".json"))for s in range(8)]
    assert all(r["slot"]==s and "A800"in r["gpu"]and r["tick"]=="time"
               for s,r in enumerate(logs))
    assert len({r["torch"]for r in logs})==1
    summaries_out=summaries([u for z in logs for u in z["times"]])
    expected=("lanes.csv","aggregate.csv","amortized.csv","runs.json")
    for name,v in zip(expected,summaries_out):table(d/name,v)
    ar.put(d/"runs.json",logs)
    ar.put(d/"manifest.json",dict(sha256={k:ar.stamp(d/k)for k in expected}))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in (*expected,"manifest.json"):
            z.writestr(zipfile.ZipInfo(k),(d/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    ar.write(home/("latency68_"+h[:12]+".zip"),buf.getvalue())
    for row in summaries_out[-1]:
        if row["gap"]==14 and row["reuses"]in (1,28):print(row)
    print("archive",h,len(buf.getvalue()),flush=True)


def run(home,slot):
    assert slot in range(8) and torch.cuda.device_count()==1
    name=torch.cuda.get_device_name()
    assert "A800" in name
    path=home/RUN/(str(slot)+".json")
    if path.exists():
        doc=ar.get(path)
        assert doc["slot"]==slot and doc["gpu"]==name and doc["tick"]=="time"
        return
    verify("cuda")
    deciders,_=learn68.restore_all(home,slot,"time")
    readers={k:match68.get(home,slot,k,"time")[0]for k in READERS}
    policy={k:deciders[k]for k in POLICIES}
    torch.manual_seed(680112+slot)
    data=measure(slot,readers,policy,"cuda")
    ar.put(path,dict(slot=slot,tick="time",torch=str(torch.__version__),gpu=name,times=data))


if __name__=="__main__":
    configure()
    job,slot,home=sys.argv[1:]
    assert job==RUN
    if slot=="collect":collect(Path(home))
    else:
        run(Path(home),int(slot))
        print("end",slot,flush=True)
