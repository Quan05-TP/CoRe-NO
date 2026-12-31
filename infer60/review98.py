"""Aggregate every developed profile and intervention on opened systems."""
from pathlib import Path
import time,sys,numpy as np,torch
from . import resolve_dev88 as d, history88 as net, opened80 as old, bridge89 as b
from . import reconcile98 as r, state94 as s, probe90 as p, paired90 as twins, generator81 as gen
from .registry import table,ar
from .design80 import rms,ctr


def read(root,tag):
    f=root/f"{tag}.json"
    doc=ar.get(f)
    assert tuple(doc["labels"])==s.NAMES
    items=ar.load(f.with_suffix(".npz"),doc["sha"])
    z,v=[torch.tensor(items[k])for k in ("z","v")]
    assert len(z)==doc["n"] and z.shape[2:]==(3,10,16)
    return z,v


def profiles(home,tag,n):
    first=read(home/"profile94a",tag)
    if len(first[0])<n:
        first=tuple(map(torch.cat,zip(first,read(home/"more94a",tag))))
    second=read(home/"profile97a",tag)
    z,v=[torch.cat(a,2)for a in zip(first,second)]
    assert len(z)==n
    return z,v


def pairdev(home):
    for g in twins.GAPS:
        for law in twins.MODES:
            for kind in twins.FAMILIES:
                tag=f"{law}_{kind}_{g}"
                h,q,y=p.read(home/"verify90a",law,g,kind,"cpu","verify")
                unit=rms(ctr(gen.packet(q,g)[1]))
                z,v=profiles(home,tag,len(h))
                state=r.profiler(z,v,unit)
                # With no H89 fallback measure just the state-dependent
                # contribution, and the corresponding direct estimators.
                zero=state[0][:,:,0]*0.
                trial,diags=r.apply(state,zero)
                a,c=[s.grade(x,f)[0]for x,f in zip(z.chunk(2,2),v.chunk(2,2))]
                values=torch.cat((trial,a,c),2)
                labels=(*r.ROLES,*["H94_"+k for k in s.NAMES],*["H97_"+k for k in s.NAMES])
                test=p.score(values,y,labels,g,law,kind,0)
                for row in test:
                    row.update(confidence=float(diags[...,7].mean()),mass=float(diags[...,23].mean()),
                            clock_hit=float((diags[...,10]==32.).double().mean()),
                            domain_hit=float((diags[...,12]==1.).double().mean()),
                            second=float(diags[...,13].mean()))
                    yield row


@torch.no_grad()
def run(root,home,slot,count):
    assert count==8
    start=time.time()
    torch.set_num_threads(2)
    rows=[]
    audit=[]
    for n,g,args,dc,y in d.setup(home):
        z,v=profiles(home,n+str(g),len(y))
        unit=args[0][1][:,20:]
        state=r.profiler(z,v,unit)
        for clock in ("early","fixed","time"):
            q=net.read(home/"history88a",n,g,slot,clock)
            raw,diag=b.evaluate(*args,q)
            trial,details=r.apply(state,raw[:,:,0],raw[:,:,1])
            names=r.ROLES
            if slot==0 and clock=="early":
                a,c=[s.grade(x,f)[0]for x,f in zip(z.chunk(2,2),v.chunk(2,2))]
                sel=state[2]
                true=rms(ctr(y))
                full=ctr(state[0][:,:,0])
                reference=ctr(raw[:,:,0])
                err=rms(full-ctr(y))
                alt=rms(reference-ctr(y))
                score=sel[...,23]
                for lo,hi in ((0.,.01),(.01,.10),(.10,.50),(.50,.90),(.90,1.0001)):
                    mask=(score>=lo)&(score<hi)
                    def mean(x):return float(x[mask].mean())if mask.any()else ""
                    audit.append(dict(panel=n,gap=g,lo=lo,hi=hi,n=int(mask.sum()),
                        target_rms=float(true[mask].sum()),baseline=float(alt[mask].sum()),
                        error=float(err[mask].sum()),improved=int(((err<alt)&mask).sum()),
                        **{k:mean(sel[...,j])for j,k in enumerate(r.REPORT)}))
                trial=torch.cat((trial,a,c),2)
                names=(*names,*["H94_"+k for k in s.NAMES],*["H97_"+k for k in s.NAMES])
            error,full=old.ratios(trial+dc[...,None,None],y)
            for k,name in enumerate(names):
                rows.append(dict(panel=n,gap=g,slot=slot,clock=clock,arm=name,error=error[k],
                   full=full[k],mass=float(details[...,23].mean()),second=float(details[...,13].mean())))
            if clock=="early":
                print(n,g,*["%.5f"%error[names.index(k)]for k in ("Spatial","Active","NoState","First","Second","OffGrid","Stable","Coherent","Loose")],
                      round(time.time()-start,2),flush=True)
    table(root/f"summary{slot}.csv",rows)
    if slot==0:
        table(root/"audit.csv",audit)
        table(root/"pairdev.csv",pairdev(home))
    print("end",slot,flush=True)


if __name__=="__main__":
    root,home,slot,count=sys.argv[1:]
    run(Path(root),Path(home),int(slot),int(count))
