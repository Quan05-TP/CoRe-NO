"""Timing and leakage smoke tests on development examples, never on new records."""
import sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import clock,configure
from . import transfer73 as tr,manifest73 as m,probe73 as dev,compare73 as c,book70 as b
from .registry import ar,TICKS,SLOTS,table
from .report69 import archive


def analytical(g,x,q):
    support={}
    ref=[]
    for k in tr.support.CPU:
        fn=tr.kernels if k=="AKR"else tr.traces
        past=[]
        for a,plan in enumerate(b.design(g)):
            v,u=b.replay.units(x[:,:,a].reshape(-1,75).cpu().numpy())
            y=fn(v.astype("d"),plan)[k].astype("f")*u
            past.append(y.reshape(-1,32,16))
        support[k]=np.stack(past,2)
    for a,plan in enumerate(b.design(g)):
        v,u=b.replay.units(q[:,:,a].reshape(-1,75).cpu().numpy())
        series=tr.references(v,plan)
        ref.append(np.stack(list(series.values()),1).astype("f")*u[:,None])
    return support,lambda a:ref[a]


def isolate(g,x,y,p,q,bundle):
    # Intervene on other histories, times, the other five optional sets,
    # and all future readings. Hold the evaluated layout and its pilot fixed.
    c0=c.evaluate(g,x,y,bundle,p,q)
    n=q.size(1)
    for a in (0,5):
        j=1
        p1=p[:1,j:j+1].clone()
        q1=q[:1,j:j+1].clone()
        q1[...,27:]=q1[...,27:].flip(-2)
        q1[:,:,a]=q[:1,j:j+1,a]
        assert not torch.equal(q1,q[:1,j:j+1])
        d=c.evaluate(g,x[:1],y[:1],bundle,p1,q1)
        for k in ("estimate","field","audit"):
            lhs,rhs=c0[k][j],d[k][0]
            if k!="estimate":lhs,rhs=lhs[a],rhs[a]
            torch.testing.assert_close(lhs,rhs,atol=3.e-5,rtol=1.e-4)
        torch.testing.assert_close(c0["choice"][j],d["choice"][0])
        z=c.evaluate(g,x[:1],y[:1],bundle,pilot=p1)
        torch.testing.assert_close(d["choice"],z["choice"])
        torch.testing.assert_close(d["estimate"],z["estimate"])
    return n


@torch.no_grad()
def run(home,i,job):
    configure()
    tr.throughput()
    inv=b.identities(home)
    spec=m.weight(home,i)
    tick=TICKS[i//4]
    numbers=[]
    for g in m.m.GAPS:
        h,p,q,_=dev.data(home,inv,"Rossby",g)
        sl=slice(0,10)
        h,p,q=h[sl],p[sl],q[sl]
        x,y=b.data.gather(h,g)
        n=p.size(0)*p.size(1)
        kit=c.init(home,i,tick)
        isolate(g,x,y,p,q,kit)
        print("isolated",i,tick,g,n,flush=True)
        info=dict(slot=i,clock=tick,gap=g,queries=n)
        if g==14:
            t=clock("cuda")
            src,observe=analytical(g,x,q)
            info["reference"]=clock("cuda")-t
            for phase in m.STAGES:
                buy=phase==m.ORDER
                pack=tr.initial(home,i,tick,buy,spec,"cuda")
                state=(tr.orders69.constructs if buy else tr.models.controls)(g,"cuda")
                torch.cuda.reset_peak_memory_stats()
                t=clock("cuda")
                if buy:d=tr.purchase(g,h,x,y,p,pack,state)
                else:d=tr.predict(g,h,x,y,q,pack,state,src,observe)
                info[phase]=clock("cuda")-t
                info[phase+"_mem"]=torch.cuda.max_memory_allocated()
                m.validate(d,n,phase)
                print("benchmark",i,phase,n,info[phase],info[phase+"_mem"],flush=True)
            numbers.append(info)
        print("complete",i,g,n,flush=True)
    table(home/job/(str(i)+".csv"),numbers)
    print("end",i,flush=True)


def collect(home,job):
    from .report import read
    rows=[x for i in SLOTS for x in read(home/job/(str(i)+".csv"))]
    output=home/job/"tables"
    table(output/"smoke.csv",rows)
    items=[q for i in SLOTS for q in c.weights(home,i)[1]]
    assert len(items)==224
    table(output/"training.csv",items)
    data=[]
    for i in SLOTS:
        for role in c.learn.TASKS:
            path=c.learn.data.file(home,i,role)
            proof=ar.get(path/"proof.json")
            seconds=sum(m.checked(path/(k+".json"),sha)["seconds"]for k,sha in proof["parts"].items())
            data.append(dict(slot=i,role=role,seconds=seconds,sha=ar.stamp(path/"proof.json")))
    table(output/"preparation.csv",data)
    archive(home,output,["smoke.csv","training.csv","preparation.csv"],"smoke73_")


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    if i=="collect":collect(Path(home),job)
    else:run(Path(home),int(i),job)
