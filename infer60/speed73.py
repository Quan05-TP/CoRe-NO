"""Measure throughput using repeated, previously published development blocks."""
import sys
from pathlib import Path
import torch
import numpy as np
from reach53.budget import configure,clock
from . import probe73 as dev,transfer73 as tr,manifest73 as m,smoke73 as prev,book70 as b
from .registry import TICKS,ar,table


@torch.no_grad()
def run(home,i,job):
    configure()
    tr.throughput()
    g=14
    t=TICKS[i%2]
    w=m.weight(home,i)
    h,p,q,_=dev.data(home,b.identities(home),"Rossby",g)
    count=8
    h=h[:count]
    p=p[:count].repeat(1,46,1)
    q=q[:count].repeat(1,46,1,1)
    x,y=b.data.gather(h,g)
    n=p.size(0)*p.size(1)
    prior,ref=prev.analytical(g,x,q)
    rows=[]
    for phase in m.STAGES:
        buy=phase==m.ORDER
        kit=tr.initial(home,i,t,buy,w,"cuda")
        state=(tr.orders69.constructs if buy else tr.models.controls)(g,"cuda")
        torch.cuda.reset_peak_memory_stats()
        start=clock("cuda")
        if buy:z=tr.purchase(g,h,x,y,p,kit,state)
        else:z=tr.predict(g,h,x,y,q,kit,state,prior,ref)
        elapsed=clock("cuda")-start
        m.validate(z,n,phase)
        rows.append(dict(slot=i,clock=t,queries=n,phase=phase,seconds=elapsed,
                    peak=torch.cuda.max_memory_allocated()))
        print("complete",i,phase,n,round(elapsed,3),rows[-1]["peak"],flush=True)
        del z,kit
    table(home/job/(str(i)+".csv"),rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    run(Path(home),int(i),job)
