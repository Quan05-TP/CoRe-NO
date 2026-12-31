"""End-to-end warm inference costs of active and matched state controls."""
from pathlib import Path
import sys,time,numpy as np,torch
from . import operator105 as op,state105 as s,common96 as c,packet96 as d
from . import speed98 as b, source74 as src, bridge89 as bridge,history88 as net
from .registry import table
from reach53.budget import clock,configure


def passive(model,h,q,g):
    x=c.tr.packet(h,q,g)
    f,fd,_=c.fr.packet(h,q,g,4)
    t,_=c.trans.packet(h,q,g)
    k=c.c.linear(h,q,g)
    chart=net.chart(model,c.c.history(h,q,g),g)
    z,a=bridge.evaluate(x,g,k,f,fd,t,chart)
    hist=c.r.solve(*x)[0]
    y,v=s.kernels.packet(h,q,g,2)
    dc=c.dc.offsets(h,q,g)[...,c.LEVEL]
    field=op.spatial(x,g,k,z,a,hist,y,v,chart)
    return x[1][:,20:],field,dc


def forecast(model,h,q,g,key):
    unit,field,dc=passive(model,h,q,g)
    if key=="local":return field[0]+dc[...,None]
    mode="frozen" if key=="frozen"else"free"
    z=s.compute(h,q,g,mode)
    a=op.conditional(z["z"],z["v"],z["length"],unit,g)
    out=op.component(a,field[0],1 if key=="packet"else 0)
    return out+dc[...,None]


@torch.no_grad()
def run(root,i,home):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    out=[]
    slots=(2,3)
    assert i in slots
    g=(14,4)[slots.index(i)]
    model=c.n1.tune.models(home,i,"time",b.KEYS[81],"cuda",names=["Chart81"])["Chart81"]
    h0,q0,_=src.fetch(home,i,"field",g,0)
    for ticks in (1,10):
        h=h0[:2]
        q=q0[:2,:1].repeat(1,ticks,1).contiguous()
        if ticks>1:q[:,1:]=q0[2:2+2*(ticks-1),0].reshape(2,ticks-1,75)
        keys=["local","free","frozen","packet"]
        for j in range(5):
            for n in range(len(keys)):
                name=keys[(n+i+j)%len(keys)]
                torch.cuda.reset_peak_memory_stats()
                tt=clock("cuda")
                value=forecast(model,h,q,g,name)
                duration=clock("cuda")-tt
                peak=torch.cuda.max_memory_allocated()
                assert value.isfinite().all()
                out.append(dict(slot=i,gap=g,ticks=ticks,n=len(h),repeat=j,role=name,
                    warmup=int(j==0),seconds=duration,peak=peak))
                print("cost",i,ticks,j,name,round(duration,3),flush=True)
    table(root/f"cost{i}.csv",out)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    run(Path(job),int(i),Path(home))
