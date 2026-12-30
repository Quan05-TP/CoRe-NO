"""All H69–H72 comparators plus signed gain transfer on the frozen lab inventories.

Phase 1 has no optional sensor input. Phase 2 has no target input. Every field
is produced from a single layout, with an audit file for the paired score.
"""
import time,sys
from pathlib import Path
import torch
import numpy as np
from reach53.budget import configure,clock,purge
from reach53.horizon_forecast import kernels,traces,references
from . import manifest73 as d, compare73 as c, compare72 as trial
from . import book70 as b, support70 as support, readout70 as read
from . import lock70,compare70 as models,orders69
from .registry import TICKS,SLOTS,ar,save,table
from .manifest73 import ORDER,FORE,SUP,REF,READERS,ACTIONS

# One four-card node hosts four simultaneous seed jobs. Each call is on a
# bounded number of full histories. No query batches enter a model as time.
CAP=3300
FAST=(1024,512,512)


def throughput(sizes=FAST):
    models.f.BATCH,models.f.SPLIT,orders69.CHUNK=sizes


def support_fields(home,source,phase,i,key):
    assert phase in (SUP,REF)
    raw=key if phase==SUP else d.seal(home,source,ORDER,key)["raw"]
    book=d.raw(home,source,raw)
    d.root(home,source,phase).mkdir(parents=True,exist_ok=True)
    tasks=[(k,method)for k in d.ordered(book)for method in
           (support.CPU if phase==SUP else range(6))]
    for k,method in tasks[i::8]:
        p=d.reference(home,source,phase,k,method)
        f=p.with_suffix(".json")
        if not f.exists():
            start=time.monotonic()
            row=book[k]
            g=row["gap"]
            if phase==SUP:
                h=d.data(home,book,row,"history")
                z=h[:,b.source_book("Cavity",g)[1]].reshape(-1,6,75)
                alg=kernels if method=="AKR"else traces
                out=[]
                for a,plan in enumerate(b.design(g)):
                    v,u=b.replay.units(z[:,a])
                    y=alg(v.astype("d"),plan)[method].astype("f")*u
                    out.append(y.reshape(-1,32,16))
                field=np.stack(out,2)
            else:
                p0=d.data(home,book,row,"pilot")
                opt=d.data(home,book,row,"extra")[:,:,method]
                packet=np.concatenate((p0,opt),-1).reshape(-1,75)
                out=[]
                for a in range(0,len(packet),2048):
                    v,u=b.replay.units(packet[a:a+2048])
                    series=references(v,b.design(g)[method])
                    assert tuple(series)==models.ORIGINAL_LINEAR
                    out.append(np.stack(list(series.values()),1).astype("f")*u[:,None])
                field=np.concatenate(out)
            sha=save(p,field=field)
            ar.put(f,dict(parent=key,id=p.name,sha=sha,seconds=time.monotonic()-start))
        assert d.receipt(p,key)["sha"]==ar.stamp(p)
        print("complete",i,p.name,flush=True)


def initial(home,i,t,buy,weights,device):
    a=c.init(home,i,t,buy,device)
    v=trial.init(home,i,t,buy,device)
    if buy:return a,v,support.initialize(home,i,t,device)
    core=read.restore(home,i,t,device)
    legacy=models.prepare(home,i,t,weights["legacy"]["source"],device)
    return a,v,core,legacy


def section(n,m,cap=CAP):
    bsz=max(1,min(64,cap//m))
    for j in range(0,n,bsz):
        yield slice(j,min(j+bsz,n))


def purchase(g,h,x,y,p,kit,state):
    ours,method,pack=kit
    data=c.evaluate(g,x,y,ours,pilot=p)
    new=trial.actions(g,h,x,y,p,method)[0]
    a=lock70.decide(pack,g,x,y,p)[0]
    legacy=support.past_choices(pack,g,x,y,p,state)
    return dict(choice=np.column_stack((data["choice"].cpu().numpy(),
                                       new.cpu().numpy(),a,legacy)),
                estimate=data["estimate"].cpu().numpy())


def predict(g,h,x,y,q,kit,state,prior,observe):
    ours,method,core,legacy=kit
    data=c.evaluate(g,x,y,ours,paid=q)
    new=trial.read(g,h,x,y,q,method)[0]
    v=[read.read(g,a,x[:,:,a],y,q[:,:,a],core)[0]for a in range(6)]
    other=models.evaluate(g,x,y,q,legacy,state,prior,observe)
    return dict(field=np.concatenate((data["field"].cpu().numpy(),new.cpu().numpy(),
                     torch.stack(v,1).cpu().numpy(),other),2),audit=data["audit"].cpu().numpy())


def runplan(home,source,key,raw,phase,k,book,kit,state):
    row=book[k]
    g=row["gap"]
    h=torch.as_tensor(d.data(home,book,row,"history"),device="cuda")
    p=torch.as_tensor(d.data(home,book,row,"pilot"),device="cuda")
    x,y=b.data.gather(h,g)
    n,m=p.shape[:2]
    if phase==FORE:
        extra=torch.as_tensor(d.data(home,book,row,"extra"),device="cuda")
        prior={a:d.forecast(home,source,SUP,k,a,raw)for a in support.CPU}
        references=[d.forecast(home,source,REF,k,a,key)for a in range(6)]
    t0=clock(h.device)
    result={}
    for sl in section(n,m):
        if phase==ORDER:
            data=purchase(g,h[sl],x[sl],y[sl],p[sl],kit,state)
        else:
            q=torch.cat((p[sl,:,None].expand(-1,-1,6,-1),extra[sl]),-1).contiguous()
            hist={a:v[sl]for a,v in prior.items()}
            def observe(a):return references[a][sl.start*m:sl.stop*m]
            data=predict(g,h[sl],x[sl],y[sl],q,kit,state,hist,observe)
        d.validate(data,m*(sl.stop-sl.start),phase)
        if not result:
            result={name:np.empty((n*m,*v.shape[1:]),dtype=v.dtype)for name,v in data.items()}
        for name,v in data.items():result[name][sl.start*m:sl.stop*m]=v
        del data
        print("block",phase,k,sl.stop*m,round(clock(h.device)-t0,3),flush=True)
    return result,clock(h.device)-t0


@torch.no_grad()
def run(home,source,phase,i,key):
    assert phase in d.STAGES and i in SLOTS
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    throughput()
    buy=phase==ORDER
    parent=None if buy else d.seal(home,source,ORDER,key)
    raw=key if buy else parent["raw"]
    book=d.raw(home,source,raw)
    weights=d.weight(home,i)
    if not buy:assert weights==parent["slots"][str(i)]["weights"]
    folder=d.root(home,source,phase)/str(i)
    folder.mkdir(parents=True,exist_ok=True)
    states={g:(orders69.constructs if buy else models.controls)(g,"cuda")for g in d.m.GAPS}
    files={}
    times=[]
    for t in TICKS:
        purge()
        kit=initial(home,i,t,buy,weights,"cuda")
        for k in d.ordered(book):
            row=book[k]
            g=row["gap"]
            p=d.location(home,source,phase,i,t,k)
            f=p.with_suffix(".json")
            if not f.exists():
                torch.cuda.reset_peak_memory_stats()
                z,elapsed=runplan(home,source,key,raw,phase,k,book,kit,states[g])
                d.validate(z,d.size(row),phase)
                sha=save(p,**z)
                del z
                timing=dict(slot=i,clock=t,record=row["name"],stride=row["stride"],gap=g,
                        source=source,n=d.size(row),seconds=elapsed,peak=torch.cuda.max_memory_allocated())
                ar.put(f,dict(parent=key,id=p.name,phase=phase,sha=sha,time=timing,weights=weights))
            rec=d.receipt(p,key)
            assert rec["sha"]==ar.stamp(p)and rec["phase"]==phase and rec["weights"]==weights
            files[p.stem]=rec["sha"]
            times.append(rec["time"])
            print("complete",i,t,k,round(rec["time"]["seconds"],3),flush=True)
        del kit
    assert len(files)==len(times)==len(book)*2
    ar.put(folder/"proof.json",dict(files=files,timing=times,slot=i,parent=key,phase=phase,weights=weights))


def collect(home,source,phase,key):
    raw=key if phase==ORDER else d.seal(home,source,ORDER,key)["raw"]
    book=d.raw(home,source,raw)
    folder=d.root(home,source,phase)
    refs={}
    for k in book:
        for step in ((SUP,)if phase==ORDER else (SUP,REF)):
            for alg in (support.CPU if step==SUP else range(6)):
                p=d.reference(home,source,step,k,alg)
                r=d.receipt(p,raw if step==SUP else key)
                assert r["sha"]==ar.stamp(p)
                refs[p.name]=r
    slots={}
    times=[]
    for i in SLOTS:
        row=ar.get(folder/str(i)/"proof.json")
        assert row["slot"]==i and row["parent"]==key and row["phase"]==phase
        assert row["weights"]==d.weight(home,i)
        assert len(row["files"])==len(row["timing"])==len(book)*2
        for t,k,spec in d.plans(book):
            p=d.location(home,source,phase,i,t,k)
            # The writer has validated every value and shape before saving.
            # Reread each hash here. Score stage revalidates all arrays.
            assert ar.stamp(p)==row["files"][p.stem]
            r=d.receipt(p,key)
            assert row["files"][p.stem]==r["sha"]and row["weights"]==r["weights"]
        slots[str(i)]=row
        times.extend(row["timing"])
        print("verified",source,phase,i,flush=True)
    table(folder/"cost.csv",times)
    out=folder/"seal.json"
    ar.put(out,dict(source=source,phase=phase,parent=key,raw=raw,slots=slots,weights=d.WEIGHTS,
                      ref=refs,actions=ACTIONS,readers=READERS,cost=ar.stamp(folder/"cost.csv")))
    sha=ar.stamp(out)
    d.seal(home,source,phase,sha)
    print("sealed",source,phase,sha,flush=True)


if __name__=="__main__":
    stage,i,path,source,phase,key=sys.argv[1:]
    home=Path(path)
    configure()
    if i=="collect":collect(home,source,phase,key)
    else:
        if phase in (SUP,REF):support_fields(home,source,phase,int(i),key)
        else:run(home,source,phase,int(i),key)
        print("end",i,flush=True)
