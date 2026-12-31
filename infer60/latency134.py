"""Synchronized deployment cost on source-only packets, one reader at a time."""
from pathlib import Path
import time,sys,torch,numpy as np
from . import read132 as m,source74 as src,controls85 as old
from .registry import ar,table
from .report69 import archive
from reach53 import horizon_forecast as lib
from reach53.budget import configure,clock

c=m.c
d=m.d
tr=m.tr
SLOTS=range(8)
REPS=5
GROUPS=(117,118)
LABELS=tr.LEARNERS


def benchmark(rows,i,n,g,stage,method,fn,iterations=REPS):
    # Warm the specific path once. Memory is relative to the allocation
    # before each invocation, excluding model weights and resident buffers.
    durations=[]
    peaks=[]
    for j in range(iterations+1):
        torch.cuda.reset_peak_memory_stats()
        initial=torch.cuda.memory_allocated()
        start=clock("cuda")
        z=fn()
        elapsed=clock("cuda")-start
        peak=torch.cuda.max_memory_allocated()-initial
        if j:
            durations.append(elapsed*1000.)
            peaks.append(peak)
        if j!=iterations:del z
    rows.append(dict(slot=i,gap=g,histories=n,requests=n,stage=stage,method=method,
          reps=iterations,median_ms=np.median(durations),min_ms=min(durations),
          max_ms=max(durations),peak_bytes=max(peaks)))
    print("cost",g,n,stage,method,round(rows[-1]["median_ms"],3),flush=True)
    return z


def trace(q,g):
    # This reference routine computes the two Trace variants together.
    v=q.cpu().numpy().reshape(-1,75)
    x,u=old.lib.b.replay.units(v)
    ans=lib.traces(x.astype("d"),old.l.array(g)[0])
    return torch.as_tensor(np.stack(list(ans.values()),1).astype("f")*u[:,None],device="cuda")


def state(h,q,g):
    return m.spec.state.fit(h,q,g,"free")


def views(lin,aux,ext,s,prior,g):
    x,f,fd,t,p,hint=c.restore(aux)
    use=m.support.license(s["z"],s["v"],s["length"],aux["unit"][:,20:],g)
    return m.ep.evidence(x,g,lin["legacy"],f,t,ext["kernel"],ext["details"],prior,use)


def readers(home,i,key):
    assert ar.stamp(home/tr.SELECTION/"weights.json")==key
    candidates=m.load(home,key,i,"time")
    keys=m.keys(home)
    models={k:v.tune.models(home,i,"time",keys[k],"cuda")
           for k,v in zip(m.VERSIONS,m.MODULES)if k in GROUPS}
    anchor=m.features.anchor.anchor(home,i,"cuda")
    return candidates,models,anchor


@torch.no_grad()
def profile(home,root,i,key,quick=False):
    configure()
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    if quick:
        keys=m.keys(home)
        models={k:v.tune.models(home,i,"time",keys[k],"cuda")
               for k,v in zip(m.VERSIONS,m.MODULES)if k in GROUPS}
        anchor=m.features.anchor.anchor(home,i,"cuda")
        policies={k:tr.m.Policy("Envelope").eval()for k in LABELS}
    else:
        policies,models,anchor=readers(home,i,key)
    rows=[]
    for g in ((14,)if quick else (14,4)):
        h0,q0,_=src.fetch(home,i,"field",g,0)
        for n in ((1,)if quick else (1,4)):
            h,q=h0[:n].contiguous(),q0[:n,:1].contiguous()
            assert h.shape==(n,4060)and q.shape==(n,1,75)
            def run(stage,label,fn,reps=REPS):
                return benchmark(rows,i,n,g,stage,label,fn,1 if quick else reps)
            run("direct","AKR",lambda:old.old.akr(q,g,0))
            run("direct","H53",lambda:old.old.h53(anchor,q,g,0))
            trace0=run("direct","TraceAndJ0",lambda:trace(q,g))
            check=old.linear(h,q,g)[:,20:,[old.BASIC.index(k)for k in ("Trace","TraceJ0")]]
            torch.testing.assert_close(trace0,check[:,0],atol=1.e-7,rtol=1.e-5)
            run("library","HistoryFive",lambda:old.m.predict(h,q,g,anchor))
            lin=run("shared","Linear",lambda:c.linear(h.cpu(),q.cpu(),g))
            def cpu(obj):return {k:v.cpu()for k,v in obj.items()}
            aux=run("shared","Common",lambda:cpu(c.common(h,q,g)))
            ext=run("shared","Exterior",lambda:m.spec.state.fit(h,q,g,"exterior"))
            raw,scale,prior=run("shared","History",lambda:m.prepare(anchor,h,q,g))
            free=run("shared","Free",lambda:state(h,q,g),2)
            base=run("shared","Evidence",lambda:views(lin,aux,ext,free,prior.cpu(),g))
            # Rotate the order of readers across training slots.
            order=np.random.default_rng(8572+i*2+g+n).permutation(len(LABELS))
            for j in order:
                label=LABELS[j]
                model=models[int(label[-3:])][label]
                def read():
                    z=model(raw.flatten(0,1)).double().view(n,1,16)
                    return m.ctr(z*scale[...,None]).cpu()
                z=run("private",label,read)
                def solve():
                    parts=tr.pack(m.old.join(base,z),label)
                    out=policies[label](parts).double().view(n,1,16)
                    return m.ctr(out)*base["scale"][...,None]+lin["level"][...,c.LEVEL,None]
                val=run("action",label,solve)
                assert torch.isfinite(val).all()
    name=f"slot{i}.csv"
    table(root/name,rows)
    ar.put(root/f"slot{i}.json",dict(slot=i,sha=ar.stamp(root/name),key=key,quick=quick))
    print("done",i,len(rows),flush=True)


def collect(home,root,key):
    import csv
    costs=[]
    rows=[]
    for i in SLOTS:
        fname=root/f"slot{i}.csv"
        record=ar.get(root/f"slot{i}.json")
        assert record==dict(slot=i,key=key,sha=ar.stamp(fname),quick=False)
        with fname.open()as f:data=list(csv.DictReader(f))
        assert len(data)==34*4
        rows.extend(data)
        for n in (1,4):
            for g in (14,4):
                x=[q for q in data if int(q["gap"])==g and int(q["histories"])==n]
                y={(q["stage"],q["method"]):float(q["median_ms"])for q in x}
                assert len(y)==len(x)==34
                shared=sum(v for (t,j),v in y.items()if t=="shared")
                for label in LABELS:
                    marginal=y["private",label]+y["action",label]
                    costs.append(dict(slot=i,gap=g,n=n,method=label,shared=shared,
                         free=y["shared","Free"],reader=y["private",label],
                         action=y["action",label],increment=marginal,total=shared+marginal))
    table(root/"stages.csv",rows)
    table(root/"deployment.csv",costs)
    ar.put(root/"setup.json",dict(calibration=key,slots=list(SLOTS),repetitions=REPS,law_repetitions=2))
    archive(home,root,["stages.csv","deployment.csv","setup.json"],"pack134_")


if __name__=="__main__":
    root,path,index,sha=sys.argv[1:]
    if index=="collect":collect(Path(path),Path(root),sha)
    else:profile(Path(path),Path(root),int(index),sha,sha=="quick")
