"""One fixed allocation of state, geometry, and negative-control experiments."""
from pathlib import Path
import sys,time,torch
from . import common96 as c,packet96 as d,state94 as first,double97 as second
from . import spectrum102 as kernels,ridge101 as front,flex103 as free,matched100 as counter
from . import reconcile98 as r,generator81 as gen
from .registry import ar
from .design80 import ctr,rms
from reach53.budget import configure,clock

MODES=("base","free","frozen","exterior")
BRANCHES=("base","free","frozen")
BATCH=2


def fixed(h,q,g):
    x,a=first.read(h,q,g,BATCH)
    y,b=second.read(h,q,g,BATCH)
    lengths=x.new_tensor(first.LENGTH*2)[None].expand(len(h),-1)
    return torch.cat((x,y),2),torch.cat((a,b),2),lengths


def frozen(h,q,g):
    views=[counter.frozen(h,q,g,L,k)for k in (False,True)for L in free.LENGTH]
    return tuple(torch.stack(x,2 if j<2 else 1)for j,x in enumerate(zip(*views)))


def compute(h,q,g,mode):
    if mode=="exterior":
        z,v=kernels.packet(h,q,g,BATCH)
        a,b=front.packet(h,q,g,BATCH)
        return dict(kernel=z,details=v,edge=a,front=b)
    fn={"base":fixed,"free":free.read,"frozen":frozen}[mode]
    z,v,L=fn(h,q,g)
    assert z.shape==(*q.shape[:2],6,10,16) and v.shape==(*q.shape[:2],6,26)
    assert L.shape==(len(h),6)
    return dict(z=z,v=v,length=L)


def fit(h,q,g,mode,batch=BATCH,report=None):
    chunks=[]
    for a,b in zip(h.split(batch),q.split(batch)):
        rec=compute(a,b,g,mode)
        assert all(v.isfinite().all() for v in rec.values())
        chunks.append({k:v.cpu()for k,v in rec.items()})
        if report and len(chunks)%12==0:report(len(chunks)*batch)
    return {k:torch.cat([v[k] for v in chunks]) for k in chunks[0]}


@torch.no_grad()
def run(root,i,home,stages):
    assert root==c.ROOT and set(stages)<=set(MODES)
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    configure()
    begin=clock("cuda")
    for row in c.assign(home,i,8):
        group,tag,g,n,t,sha=row
        for mode in stages:
            f=d.path(home/root,group,tag,mode)
            if d.done(f,c.LOCK,sha):continue
            h,q=d.read(home,c.LOCK,row,"cuda")
            def report(k):print("step",mode,i,tag,k,n,round(time.time()-tt,2),flush=True)
            start=clock("cuda")
            tt=time.time()
            torch.cuda.reset_peak_memory_stats()
            out=fit(h,q,g,mode,12 if mode=="exterior"else BATCH,report)
            elapsed=clock("cuda")-start
            peak=torch.cuda.max_memory_allocated()
            d.write(f,c.LOCK,sha,out,slot=i,seconds=elapsed,peak=peak,stage=mode)
            print("ready",mode,i,tag,n,round(elapsed,2),round(clock("cuda")-begin,2),flush=True)
    print("end","+".join(stages),i,flush=True)


if __name__=="__main__":
    job,i,home,*modes=sys.argv[1:]
    run(job,int(i),Path(home),modes or MODES)
