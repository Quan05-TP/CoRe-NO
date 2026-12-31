"""Matched readout and structural interventions, old studies only."""
from pathlib import Path
import time,sys,torch
from . import opened80 as dev,choose91 as tune,basis91 as x, dynamics91 as d
from .registry import ar,save,table


ALT=("ReversePath91","NoLag91","ReverseLag91","NoPath91","Shuffle91","SymAtTest91")


def interventions(model,b):
    assert model.name=="Transport91"
    s,m,w,i=model.direction.clone(),model.lag.clone(),model.weight.clone(),model.perm.clone()
    try:
        model.direction.fill_(-1.)
        opposite=model(b)
        model.direction.copy_(s)
        model.lag.zero_()
        quiet=model(b)
        model.lag.fill_(-1.)
        reverse=model(b)
        model.lag.copy_(m)
        model.weight.zero_()
        zero=model(b)
        model.weight.copy_(w)
        model.perm.copy_(i.unflatten(0,(4,5))[:,[0,3,1,4,2]].reshape(-1))
        shuffle=model(b)
        model.perm.copy_(i)
        model.direction.zero_()
        even=model(b)
        return [opposite,quiet,reverse,zero,shuffle,even]
    finally:
        model.direction.copy_(s)
        model.lag.copy_(m)
        model.weight.copy_(w)
        model.perm.copy_(i)


def runset(models,raw,scale,ablate=True):
    out=[]
    for b in raw.flatten(0,1).split(128):
        z=[model(b)for model in models.values()]
        if ablate:z.extend(interventions(models["Transport91"],b))
        out.append(torch.stack(z,1))
    return torch.cat(out).unflatten(0,tuple(scale.shape)).double()*scale[...,None,None]


prepare=x.prepare


@torch.no_grad()
def run(root,i,home,key,device,dirname,clocks):
    torch.set_num_threads(3 if device=="cpu"else 1)
    start=time.time()
    records=[]
    obj={k:tune.models(home,i,k,key,device,dirname)for k in clocks}
    for name,d,g,h,q,y in dev.studies(home,gaps=(14,4),device=device):
        x,r=prepare(h,q,g)
        for clock,models in obj.items():
            labels=tuple(models)+ALT
            pred=runset(models,x,r)
            assert pred.shape[-2]==len(labels) and pred.isfinite().all()
            f=root/f"{name}_{g}_{clock}_{i}.npz"
            sha=save(f,pred=pred.cpu().numpy())
            ar.put(f.with_suffix(".json"),dict(sha=sha,labels=labels,key=key))
            values=dev.ratios(pred,y,True)
            for j,k in enumerate(labels):
                records.append(dict(panel=name,gap=g,arm=k,clock=clock,slot=i,n=len(h),
                                    error=values[j]))
            print("checked",name,g,i,clock,min(values),labels[values.index(min(values))],
                  round(time.time()-start),flush=True)
    table(root/f"score{i}.csv",records)
    print("end",i,flush=True)


if __name__=="__main__":
    job,slot,path,device,dirname,key,*clocks=sys.argv[1:]
    run(Path(job),int(slot),Path(path),key,device,dirname,clocks or tune.CLOCKS)
