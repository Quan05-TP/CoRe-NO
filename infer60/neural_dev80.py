"""Inspect learned propagation and regression under source-frozen weights."""
from pathlib import Path
import sys,torch,time
from . import choose80 as tune,network80 as n,pencil80 as p,opened80 as dev
from .registry import table,ar
from .opened80 import norm,ctr


def perturbations(model,x):
    assert isinstance(model,p.Pencil)
    idx=model.idx.clone()
    buf=model.use.clone()
    try:
        model.idx.copy_(torch.as_tensor(p.ORDER,device=x.device))
        scrambled=model(x)
        model.idx.copy_(idx.flip(0))
        inverted=model(x)
        model.idx.copy_(idx)
        model.use[1]=0.
        even=model(x)
        model.use.copy_(buf)
        model.use[2]=-1.
        flip=model(x)
        model.use.copy_(buf)
        model.use[0]=0.
        instant=model(x)
    finally:
        model.idx.copy_(idx)
        model.use.copy_(buf)
    return (scrambled,inverted,even,flip,instant)


ALTER=("ScrambleAtTest","ReverseAtTest","EvenAtTest","FlipAtTest","MaskAtTest")


def runset(models,g,h,q):
    n0,ticks,_=q.shape
    h0=h[:,None].expand(-1,ticks,-1).flatten(0,1)
    pred=[]
    for u,v in zip(h0.split(256),q.flatten(0,1).split(256)):
        x,offset,r=n.prepare(u,v,g)
        z=[model(x)for model in models.values()]
        if "Pencil80"in models:z+=list(perturbations(models["Pencil80"],x))
        pred.append(torch.stack(z,1).double()*r[:,None]+offset[:,None])
    return torch.cat(pred).view(n0,ticks,-1,16)


@torch.no_grad()
def run(root,i,home,key,device,dirname,clocks):
    torch.set_num_threads(4 if device=="cpu"else 1)
    start=time.time()
    records=[]
    for clock in clocks:
        models=tune.models(home,i,clock,key,device,dirname)
        labels=tuple(models)+(ALTER if "Pencil80"in models else ())
        for name,d,g,h,q,y in dev.studies(home,gaps=(14,4),device=device):
            pred=runset(models,g,h,q)
            assert pred.shape[-2]==len(labels) and pred.isfinite().all()
            vals,full=dev.ratios(pred,y)
            for j,k in enumerate(labels):
                records.append(dict(panel=name,gap=g,arm=k,clock=clock,slot=i,n=len(h),
                                    error=vals[j],full=full[j]))
            print("checked",name,g,i,clock,min(vals),labels[vals.index(min(vals))],round(time.time()-start),flush=True)
    table(root/f"score{i}.csv",records)
    print("end",i,flush=True)


if __name__=="__main__":
    job,slot,path,device,dirname,key,*clocks=sys.argv[1:]
    run(Path(job),int(slot),Path(path),key,device,dirname,clocks or tune.CLOCKS)
