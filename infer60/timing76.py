"""Latency using one GPU for one model, no use of final test cases."""
from pathlib import Path
import sys,torch,numpy as np
from reach53.budget import configure
from . import compare76 as c, source74 as sim, adapt74 as base
from .registry import ar,table,SLOTS
from .report69 import archive
from .timing74 import estimate

ROOT="cost76d"


def one(g,j,history,q,reader,policy):
    anchor=reader[0][0]
    v=q[:,None,j].contiguous()
    pilot=v[...,:27]
    hist=c.a.summarize(g,history)
    def order(h):
        return c.arbitrate(h,c.a.actions(g,h,pilot)[0])[...,0].argmin(-1)
    def design(h):
        return policy[1]["Design"](c.fe.pilot(g,h,pilot)[0])[0].argmin(-1)
    def rigid(h):
        field=c.a.features(g,h,j,v)[0]
        y=base.h53(anchor,v,g,j)
        before=c.fe.pilot(g,h,pilot)[0]
        x,u,_=c.fe.packet(g,h,before,j,v,y)
        blend=reader[1]["Blend"](x[:,0])[0].double()[:,None,:]*u
        return c.band76.project(g,j,history,anchor,field,y,blend)[...,0,:]
    def read(h):
        before=c.fe.pilot(g,h,pilot)[0]
        x,u,raw=c.fe.packet(g,h,before,j,v,base.h53(anchor,v,g,j))
        blend=reader[1]["Blend"](x[:,0])[0].double()[:,None,:]*u
        return .5*blend+.5*raw[...,2,:]
    def learned(h):
        before=c.fe.pilot(g,h,pilot)[0]
        x,u,_=c.fe.packet(g,h,before,j,v,base.h53(anchor,v,g,j))
        return reader[1]["Blend"](x[:,0])[0].double()[:,None,:]*u
    re=c.recover(g,j,history,hist,v,base.h53(anchor,v,g,j),reader[1],anchor)
    out=c.order(g,hist,pilot,policy[1])
    torch.testing.assert_close(read(hist),re[:,:,0])
    torch.testing.assert_close(rigid(hist),re[:,:,c.NEW.index("Stratum")])
    torch.testing.assert_close(learned(hist),re[:,:,c.NEW.index("Blend")])
    torch.testing.assert_close(order(hist),out[...,0].argmin(-1))
    torch.testing.assert_close(design(hist),out[...,c.ORDERS.index("Design")].argmin(-1).flatten())
    yield estimate("PastReplay",lambda:c.a.summarize(g,history)[1])
    yield estimate("H53",lambda:base.h53(anchor,v,g,j))
    yield estimate("AKR",lambda:base.akr(v,g,j))
    for key,fn in (("Stratum",rigid),("GlobalLaw",order),("BlendHalf",read),("Design",design),("Blend",learned)):
        yield estimate(key+"Cached",lambda:fn(hist))
        yield estimate(key,lambda:fn(c.a.summarize(g,history)))


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    out=[]
    t="fixed"
    reader=c.build(home,i,t,"read")
    policy=c.build(home,i,t,"buy")
    for g in (14,4):
        h,q,_=sim.fetch(home,i,"field",g,0)
        token=sim.key(i,"field",g,0)
        for n in (1,32):
            for a in range(3):
                rows=[dict(slot=i,tick=t,gap=g,batch=n,layout=a,source=token,**r)
                      for r in one(g,a,h[:n],q[:n],reader,policy)]
                assert len(rows)==13
                out+=rows
                print("complete",i,g,n,a,flush=True)
    ar.put(home/ROOT/f"{i}.json",out)
    print("end",i,flush=True)


def collect(home):
    dest=home/ROOT/"tables"
    rows=[row for i in SLOTS for row in ar.get(home/ROOT/f"{i}.json")]
    assert len(rows)==len(SLOTS)*12*13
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
    archive(home,dest,["latency.csv","medians.csv"],"cost76_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    assert stage==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
