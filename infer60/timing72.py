"""Single-implementation latency on independent training inputs. No test data."""
from pathlib import Path
import sys,time
import torch,numpy as np
from reach53.budget import configure
from reach53.aperture import design
from reach53.trace_replay import normalized
from interval46 import trace
from . import compare72 as c, build72 as base, sim72 as sim, evidence72 as e
from . import action72 as pol, book70 as b
from .registry import ar,table,SLOTS
from .report69 import archive

ROOT="cost72a"
ROUNDS=11


def trace_cpu(g,a):
    layout=design(g)[a].copy()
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


def models(home,i,t):
    anchor,heads=c.init(home,i,t,False)
    _,policies=c.init(home,i,t,True)
    h70=b.bank.get(home,i,b.meta.BASE,t,"cuda")[0]
    hull=b.meta.get(home,i,"Tangent",t,"cuda")[0]
    return anchor,heads,policies,h70,hull


def minimal(v,g,a,anchor,net):
    # Drop both history-dependent proposals and all masked terms.
    first=e.ex.packets(anchor,v,g,a).double()
    kr=e.ex.krige(v,g,a).double()
    zero=torch.zeros_like(first)
    raw=torch.stack((first,kr,zero,zero,zero),2)
    n,m=v.shape[:2]
    past=v.new_zeros(n,e.H,75)
    pad=raw.new_zeros(n,e.H,e.K,16)
    u,ctx,bank=e.observed(torch.cat((past,v),1),torch.cat((pad,raw),1),g,a)
    basic=e.pilot(v[...,:27])[1]
    tag=(torch.arange(12,device=v.device)==a+6*int(g==14)).double()
    z=torch.cat((e.signed(torch.cat((basic,tag.expand(n,m,-1)),-1)),
        v.new_zeros(n,m,e.MEMORY),ctx,bank.flatten(-2).float()),-1)
    return net(z.flatten(0,1))[0].double()*u.flatten(0,1)


def one(g,a,h,q,reader):
    anchor,heads,policies,h70,hull=reader
    v=q[:,None,a].contiguous()
    pilot=v[...,:27]
    x,y=e.gather(h,g)
    maps=sim.maps(h,g)
    def pay(k="Contrast",cached=True):
        if cached:xp,yp,sp=x,y,maps
        else:
            xp,yp=e.gather(h,g)
            sp=sim.maps(h,g)
        obs=pol.history(g,xp,yp,sp,pilot,anchor)
        return policies[k](obs.flatten(0,1))[0].argmin(-1)
    def field(k="Projection",cached=True):
        if cached:xp,yp,sp=x,y,maps
        else:
            xp,yp=e.gather(h,g)
            sp=sim.maps(h,g)
        z,u=e.encode(g,a,xp[:,:,a],yp,v,sp,anchor)
        return heads[k](z.flatten(0,1))[0].double()*u.flatten(0,1)
    def old():
        xx,yy=e.gather(h,g)
        z,u,_=e.ex.encode(g,a,xx[:,:,a],yy,v,h70)
        return hull.compute(z.flatten(0,1))[0].double()*u.flatten(0,1)
    def bare():return minimal(v,g,a,anchor,heads["NoPast"])
    def ratio(x):return (x.square().mean(-1)).sqrt()
    tol=ratio(bare()-field("NoPast"))/ratio(v[:,0].double()).clamp_min(1.e-18)
    assert tol.max()<1.e-5,tol.max()
    cpu=trace_cpu(g,a)
    data=v[:,0].cpu().numpy()
    yield estimate("Trace",lambda:cpu(data),True)
    yield estimate("AKR_GPU",lambda:e.ex.krige(v,g,a))
    yield estimate("H53",lambda:e.ex.packets(anchor,v,g,a))
    yield estimate("Tangent",old)
    yield estimate("H72NoPastPruned",bare)
    yield estimate("H72Prepare",lambda:sim.maps(h,g))
    yield estimate("H72ProjectionRecompute",lambda:field(cached=False))
    yield estimate("H72ContrastRecompute",lambda:pay(cached=False))
    for k in heads:yield estimate("H72"+k,lambda:field(k))
    for k in policies:yield estimate("H72"+k,lambda:pay(k))


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    out=[]
    t="fixed"
    reader=models(home,i,t)
    for j,g in enumerate((14,4)):
        token=sim.groups(i)[j]
        assert token[-1]==g
        h,q,_,_,rec=sim.sample(home,i,"learn",j,token,"cuda")
        packet=base.shape(g,h,q)[2]
        for n in (1,32):
            a=(i+2*j)%6
            rows=[dict(slot=i,tick=t,gap=g,batch=n,layout=a,source=rec["key"],**r)
                  for r in one(g,a,h[:n],packet[:n],reader)]
            assert len(rows)==23
            out+=rows
            print("complete",i,g,n,flush=True)
    ar.put(home/ROOT/f"{i}.json",out)
    print("end",i,flush=True)


def collect(home):
    dest=home/ROOT/"tables"
    rows=[row for i in SLOTS for row in ar.get(home/ROOT/f"{i}.json")]
    assert len(rows)==len(SLOTS)*4*23
    table(dest/"latency.csv",rows)
    groups=sorted(set((r["method"],r["gap"],r["batch"])for r in rows))
    summary=[]
    for k,g,n in groups:
        subset=[r for r in rows if (r["method"],r["gap"],r["batch"])==(k,g,n)]
        assert {r["slot"]for r in subset}==set(SLOTS)and len(subset)==len(SLOTS)
        times=[r["median_ms"]for r in subset]
        summary.append(dict(method=k,gap=g,batch=n,device=subset[0]["device"],
               minimum=float(min(times)),median=float(np.median(times)),maximum=float(max(times)),
               ms_query=float(np.median(times))/n,
               max_delta_bytes=max(r["peak_increment_bytes"]for r in subset)))
    table(dest/"medians.csv",summary)
    archive(home,dest,["latency.csv","medians.csv"],"cost72_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    assert stage==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
