"""Single-implementation latency on independent training inputs. No test data."""
from pathlib import Path
import sys,time
import torch,numpy as np
from reach53.budget import configure
from reach53.trace_replay import normalized
from interval46 import trace
from . import compare74 as c, layout74 as l, source74 as sim, path74 as p
from . import adapt74 as base, physics74 as h, book70 as b
from .registry import ar,table,SLOTS
from .report69 import archive

ROOT="cost74b"
ROUNDS=11


def trace_cpu(g,a):
    layout=l.array(g)[a].copy()
    layout[:,:2]+=10
    idx=np.lexsort((layout[:,1],layout[:,0],layout[:,2]))
    op=trace._prepare(tuple(map(tuple,layout[idx])),False,0)
    def apply(data):
        v,scale=b.replay.units(data)
        z=v.astype("d")
        z-=z.mean(1,keepdims=True)
        unit=(z*z).mean(1,keepdims=True).clip(min=1.e-16)**.5
        return (normalized(z/unit,idx,op)*unit).astype("f")*scale
    return apply


def estimate(method,fn,cpu=False):
    wait=(lambda:None)if cpu else torch.cuda.synchronize
    for _ in range(3):out=fn()
    wait()
    if cpu:assert np.isfinite(out).all()
    else:assert torch.isfinite(out).all()
    del out
    if not cpu:
        torch.cuda.reset_peak_memory_stats()
        start_bytes=torch.cuda.memory_allocated()
    times=[]
    for _ in range(ROUNDS):
        wait()
        t=time.perf_counter()
        out=fn()
        wait()
        times.append((time.perf_counter()-t)*1.e3)
        del out
    peak=0 if cpu else torch.cuda.max_memory_allocated()-start_bytes
    return dict(method=method,device="cpu"if cpu else "cuda",rounds=ROUNDS,
                median_ms=float(np.median(times)),p90_ms=float(np.quantile(times,.9)),
                minimum_ms=min(times),peak_increment_bytes=peak)


def one(g,a,history,q,reader):
    anchor,heads,policies=reader
    v=q[:,None,a].contiguous()
    pilot=v[...,:27]
    def choose():
        x,y=l.gather(history,g)
        public=torch.stack([p.encode(g,j,x[:,:,j],y,pilot,None,anchor)for j in range(3)],2)
        return policies["Value"](public.flatten(0,1))[0].argmin(-1)
    def signed():
        x,y=l.gather(history,g)
        _,row,u,dc,_=p.encode(g,a,x[:,:,a],y,pilot,v,anchor)
        pred=heads["Signed"](row.flatten(0,1))[0].double()
        return h.ctr(pred).view(len(row),1,16)*u+dc
    def profile():return c.profiles(*l.gather(history,g))
    def directional():return profile()[:,1:,-1].argmax(-1)+1
    coef=profile()[:,a,-1]
    def contrast():
        if a==0:return torch.zeros_like(v[...,:16],dtype=torch.double)
        return h.shape(h.scatter(v,a)[0],a)*coef[:,None,None]
    def shared():
        # Score74 obtained the H53 mean by batching history with this packet.
        # Keep that exact batch shape to avoid a different FP32 GEMM path.
        x,_=l.gather(history,g)
        full=torch.cat((x[:,:,a],v),1)
        dc=base.h53(anchor,full,g,a).mean(-1,True)[:,-1:]
        return contrast()+dc
    refs=c.read(g,a,history,v,(anchor,heads))[0]
    torch.testing.assert_close(choose().byte(),c.buy(g,history,pilot,(anchor,policies))[0][:,0,0])
    torch.testing.assert_close(signed(),refs[:,:,0],rtol=1.e-6,atol=1.e-8)
    torch.testing.assert_close(shared(),refs[:,:,c.READERS.index("Shared")],rtol=1.e-6,atol=1.e-8)
    cpu=trace_cpu(g,a)
    values=v[:,0].cpu().numpy()
    yield estimate("Trace",lambda:cpu(values),True)
    yield estimate("AKR_GPU",lambda:base.akr(v,g,a))
    yield estimate("H53",lambda:base.h53(anchor,v,g,a))
    yield estimate("Signed",signed)
    yield estimate("Value",choose)
    yield estimate("Shared",shared)
    yield estimate("SharedContrast",contrast)
    yield estimate("Direction",directional)


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    out=[]
    t="fixed"
    anchor,heads=c.build(home,i,t,"read")
    _,policies=c.build(home,i,t,"buy")
    for g in (14,4):
        h,q,_=sim.fetch(home,i,"field",g,0)
        token=sim.key(i,"field",g,0)
        for n in (1,32):
            for a in range(3):
                rows=[dict(slot=i,tick=t,gap=g,batch=n,layout=a,source=token,**r)
                      for r in one(g,a,h[:n],q[:n],(anchor,heads,policies))]
                assert len(rows)==8
                out+=rows
                print("complete",i,g,n,a,flush=True)
    ar.put(home/ROOT/f"{i}.json",out)
    print("end",i,flush=True)


def collect(home):
    dest=home/ROOT/"tables"
    rows=[row for i in SLOTS for row in ar.get(home/ROOT/f"{i}.json")]
    assert len(rows)==len(SLOTS)*12*8
    table(dest/"latency.csv",rows)
    groups=sorted(set((r["method"],r["gap"],r["batch"],r["layout"])for r in rows))
    summary=[]
    for k,g,n,a in groups:
        subset=[r for r in rows if (r["method"],r["gap"],r["batch"],r["layout"])==(k,g,n,a)]
        assert {r["slot"]for r in subset}==set(SLOTS)and len(subset)==len(SLOTS)
        times=[r["median_ms"]for r in subset]
        summary.append(dict(method=k,gap=g,batch=n,layout=a,device=subset[0]["device"],
               minimum=float(min(times)),median=float(np.median(times)),maximum=float(max(times)),
               ms_query=float(np.median(times))/n,
               max_delta_bytes=max(r["peak_increment_bytes"]for r in subset)))
    table(dest/"medians.csv",summary)
    archive(home,dest,["latency.csv","medians.csv"],"cost74_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    assert stage==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
