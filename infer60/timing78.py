"""Latency using one GPU for one model, no use of final test cases."""
from pathlib import Path
import sys,torch,numpy as np
from reach53.budget import configure
from . import compare78 as c, source74 as sim, adapt74 as base
from .registry import ar,table,SLOTS
from .report69 import archive
from .timing74 import estimate

ROOT="cost78a"


def one(g,j,history,q,reader,policy):
    anchor=reader[0][0][0]
    v=q[:,None,j].contiguous()
    pilot=v[...,:27]
    def setup():return c.fe.setup(g,history)
    book=setup()
    def price(t,k="Marginal"):
        x=c.fe.pilot(g,t,pilot)[0]
        return policy[1][k](x.flatten(0,1))[0].argmin(-1).view(len(v),1)
    def read(t,k="Impulse"):
        x=c.fe.pilot(g,t,pilot)[0]
        z,u,_=c.fe.packet(g,t,x,j,v,base.h53(anchor,v,g,j))
        return reader[1][k](z[:,0])[0].double()[:,None,:]*u
    pred=c.responses(g,j,v,book,base.h53(anchor,v,g,j),reader[1])[0]
    order=c.order(g,pilot,book,policy[1])
    for k in c.nn.MODELS:torch.testing.assert_close(read(book,k),pred[...,c.NEW.index(k),:])
    for k in c.nn.ACTIONS:torch.testing.assert_close(price(book,k),order[...,c.ORDERS.index(k)].argmin(-1))
    yield estimate("PastReplay",lambda:setup()[1][1])
    yield estimate("H53",lambda:base.h53(anchor,v,g,j))
    yield estimate("AKR",lambda:base.akr(v,g,j))
    for key,fn in (("Marginal",price),("Impulse",read),("NoOperator",lambda h:read(h,"NoOperator")),
                   ("Both",lambda h:read(h).abs().sum(-1)+price(h)),
                   ("NoResponse",lambda h:price(h,"NoResponse"))):
        yield estimate(key+"Cached",lambda:fn(book))
        yield estimate(key,lambda:fn(setup()))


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
    archive(home,dest,["latency.csv","medians.csv"],"cost78_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    assert stage==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
