"""Matched readout and structural interventions, old studies only."""
from pathlib import Path
import time,sys,torch
from . import opened80 as dev,choose111 as tune,basis91 as x, moment111 as d
from .registry import ar,save,table


ALT=("ShuffleTest111","ReverseTest111","CoincidentTest111","Bypass111","LagTwo111","LagOne111")


def interventions(model,b):
    assert model.name=="Moment111"
    src,dst,t,mask=model.src.clone(),model.dst.clone(),model.times.clone(),model.mask.clone()
    try:
        model.times.copy_(t.unflatten(0,(4,5))[:,[0,3,1,4,2]].reshape(-1))
        shuffle=model(b)
        model.times.copy_(t)
        model.src.copy_(dst)
        model.dst.copy_(src)
        reverse=model(b)
        model.dst.copy_(dst)
        coincident=model(b)
        model.src.copy_(src)
        model.active.zero_()
        passive=model(b)
        model.active.fill_(1.)
        model.mask.copy_(mask[1:2].expand_as(mask))
        two=model(b)
        model.mask.copy_(mask[:1].expand_as(mask))
        one=model(b)
        return [shuffle,reverse,coincident,passive,two,one]
    finally:
        model.src.copy_(src)
        model.dst.copy_(dst)
        model.active.fill_(1.)
        model.times.copy_(t)
        model.mask.copy_(mask)


def runset(models,raw,scale,ablate=True):
    out=[]
    for b in raw.flatten(0,1).split(128):
        z=[model(b)for model in models.values()]
        if ablate:z.extend(interventions(models["Moment111"],b))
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
