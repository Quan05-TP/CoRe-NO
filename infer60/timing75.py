"""Matched-clock replay of deployed H75 against H74 and analytical tools."""
from pathlib import Path
import sys
import torch,numpy as np
from reach53.budget import configure
from . import compare75 as alg, compare74 as c, source74 as sim, adapt74 as base
from .registry import ar,table,SLOTS
from .report69 import archive
from .timing74 import estimate,one as old

ROOT="cost75a"


def one(g,a,history,q,reader):
    anchor=reader[0]
    yield from old(g,a,history,q,reader)
    v=q[:,None,a].contiguous()
    pilot=v[...,:27]
    prior=alg.shell.fit(g,history)
    def plan(u):
        _,x,w,scale=alg.op.infer(g,-1,u,pilot)
        score=[]
        for j in range(3):
            up,lo,_=alg.op.lossrisk(g,j,x,w["Adaptive"],scale)
            score.append(lo+(up-lo)/(1.+(8./g)**8))
        return torch.stack(score,-1).argmin(-1)
    def read(u):
        b,x,w,scale=alg.op.infer(g,a,u,v)
        source=b.response(x)
        power=1./(1.+(8./g)**4)
        def local(k):return (w[k][...,None]*source).sum(-2)
        val=power*local("Adaptive")+(1.-power)*local("Broad")
        # Same embedding shape as the sealed H53 mean in compare74.
        old_x=alg.l.gather(history,g)[0][:,:,a]
        all_v=torch.cat((old_x,v),1)
        dc=base.h53(anchor,all_v,g,a).mean(-1,True)[:,-1:]
        return alg.shell.center(val)+dc
    trace=alg.baseline(v.cpu().numpy(),g,a)
    target,signal=alg.read(g,a,history,v,(anchor,reader[1]),torch.as_tensor(trace,device=v.device))
    torch.testing.assert_close(read(prior),target[:,:,0],rtol=1.e-6,atol=1.e-8)
    torch.testing.assert_close(plan(prior),alg.score(g,prior,pilot)[0].argmin(-1))
    ref=[target[...,alg.READERS.index(k),:]for k in alg.conf.REFERENCES]
    def confidence():return alg.conf.probability(g,a,prior,v,target[:,:,0],ref)
    torch.testing.assert_close(confidence(),signal[...,:4],rtol=1.e-5,atol=1.e-6)
    yield estimate("Identify",lambda:alg.shell.fit(g,history))
    yield estimate("PriceCached",lambda:plan(prior))
    yield estimate("Price",lambda:plan(alg.shell.fit(g,history)))
    yield estimate("RecoverCached",lambda:read(prior))
    yield estimate("Recover",lambda:read(alg.shell.fit(g,history)))
    yield estimate("ConfidenceGivenPredictions",confidence)
    yield estimate("RepriceAll",lambda:alg.mc.plans(g,prior,pilot)[1])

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
                assert len(rows)==15
                out+=rows
                print("complete",i,g,n,a,flush=True)
    ar.put(home/ROOT/f"{i}.json",out)
    print("end",i,flush=True)


def collect(home):
    dest=home/ROOT/"tables"
    rows=[row for i in SLOTS for row in ar.get(home/ROOT/f"{i}.json")]
    assert len(rows)==len(SLOTS)*12*15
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
    archive(home,dest,["latency.csv","medians.csv"],"cost75_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    assert stage==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
