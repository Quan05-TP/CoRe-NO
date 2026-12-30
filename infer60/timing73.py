"""Published inference costs for individual models, isolated from the full book."""
import sys
from pathlib import Path
import torch,numpy as np
from reach53.budget import configure
from .timing72 import trace_cpu,estimate
from . import compare73 as c,routing73 as r,sim72 as sim,build72 as base,book70 as b
from .registry import ar,SLOTS,table
from .report69 import archive

ROOT="cost73a"


def helpers(g,a,h,v,anchor):
    x,y=b.data.gather(h,g)
    h0,hist=r.prepare(g,x)
    return x,y,h0,hist,r.records(g,a,x[:,:,a],y,hist,anchor)


def one(g,a,h,q,reader):
    anchor,heads,policies=reader
    v=q[:,None,a].contiguous()
    pilot=v[...,:27]
    info=helpers(g,a,h,v,anchor)
    x,y,h0,hist,past=info
    def field(name="Gain",cached=True,check=True):
        x,y,h0,_,old=info if cached else helpers(g,a,h,v,anchor)
        z,u=r.after(g,a,x[:,:,a],y,v,h0,old,anchor)
        f=heads[name](z.flatten(0,1))[0].double()*u.flatten(0,1)
        if not check:return f
        base=b.ex.packets(anchor,v,g,a).double().view(-1,16)
        return base+c.exposure(g,a,x[:,:,a],v,h0)[:,:1]*r.center(f-base)
    def purchase(cached,which):
        mu=h0 if cached else r.prepare(g,b.data.gather(h,g)[0])[0]
        return r.phy.decide(g,pilot,mu,details=True)[0][...,which].argmin(-1)
    def policy(cached=True):
        if cached:xp,yp,mu,u,old=x,y,h0,hist,history
        else:
            xp,yp=b.data.gather(h,g)
            mu,u=r.prepare(g,xp)
            old=[r.records(g,j,xp[:,:,j],yp,u,anchor)for j in range(6)]
        plan=r.action(g,pilot,mu)
        rows=torch.stack([r.before(g,j,pilot,old[j],xp[:,:,j],yp,*plan)for j in range(6)],2)
        return policies["Experiment"](rows.flatten(0,1))[0].argmin(-1)
    history=[r.records(g,j,x[:,:,j],y,hist,anchor)for j in range(6)]
    z=c.evaluate(g,x,y,reader,pilot=pilot,paid=q[:,None])
    torch.testing.assert_close(z["choice"][:,0].long(),purchase(True,2).flatten())
    torch.testing.assert_close(z["field"][:,a,0],field())
    torch.testing.assert_close(z["choice"][:,c.SELECT.index("H73Experiment")].long(),policy())
    cpu=trace_cpu(g,a)
    data=v[:,0].cpu().numpy()
    yield estimate("Trace",lambda:cpu(data),True)
    yield estimate("AKR_GPU",lambda:b.ex.krige(v,g,a))
    yield estimate("H53",lambda:b.ex.packets(anchor,v,g,a))
    yield estimate("CheckGain",field)
    yield estimate("CheckGainRecompute",lambda:field(cached=False))
    yield estimate("Exposure",lambda:c.exposure(g,a,x[:,:,a],v,h0))
    yield estimate("H73Gain",lambda:field(check=False))
    yield estimate("H73NoRecord",lambda:field("NoRecord",check=False))
    yield estimate("H73NoLaw",lambda:field("NoLaw",check=False))
    yield estimate("CheckDirect",lambda:field("Direct"))
    yield estimate("WithinLaw",lambda:purchase(True,2))
    yield estimate("WithinLawRecompute",lambda:purchase(False,2))
    yield estimate("TotalRisk",lambda:purchase(True,0))
    yield estimate("H73Experiment",policy)
    yield estimate("H73ExperimentRecompute",lambda:policy(False))


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    out=[]
    t="fixed"
    reader=c.init(home,i,t)
    for j,g in enumerate((14,4)):
        token=sim.groups(i)[j]
        assert token[-1]==g
        h,q,_,_,rec=sim.sample(home,i,"learn",j,token,"cuda")
        packet=base.shape(g,h,q)[2]
        for n in (1,32):
            a=(i+2*j)%6
            rows=[dict(slot=i,tick=t,gap=g,batch=n,layout=a,source=rec["key"],**r)
                  for r in one(g,a,h[:n],packet[:n],reader)]
            assert len(rows)==15
            out+=rows
            print("complete",i,g,n,flush=True)
    ar.put(home/ROOT/f"{i}.json",out)
    print("end",i,flush=True)


def collect(home):
    dest=home/ROOT/"tables"
    rows=[row for i in SLOTS for row in ar.get(home/ROOT/f"{i}.json")]
    assert len(rows)==len(SLOTS)*4*15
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
    archive(home,dest,["latency.csv","medians.csv"],"cost73_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    assert stage==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
