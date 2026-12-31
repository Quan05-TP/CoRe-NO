"""Matched readout and structural interventions, old studies only."""
from pathlib import Path
import time,sys,torch
from . import opened80 as dev,choose117 as tune,reader117 as x,current117 as d
from .registry import ar,save,table


ALT=("ReverseTest117","EvenTest117","ShiftTest117","FreeTest117","StaticTest117","BlendTest117")


def interventions(model,raw):
    assert model.name=="Current117"
    times=model.times.clone()
    even=model.even.clone()
    decay=model.decay.clone()
    try:
        _,static,motion,_,blend=model(raw,report=True)
        model.times.copy_(times.unflatten(0,(4,5)).flip(1).flatten())
        reverse=model(raw)
        model.times.copy_(times.unflatten(0,(4,5))[:,[0,3,1,4,2]].flatten())
        shift=model(raw)
        model.times.copy_(times)
        model.even.fill_(1.)
        pair=model(raw)
        model.even.copy_(even)
        model.decay.zero_()
        raw0=model(raw)
        return (reverse,pair,shift,raw0,static,blend)
    finally:
        model.times.copy_(times)
        model.even.copy_(even)
        model.decay.copy_(decay)


def runset(models,raw,scale):
    out=[]
    for b in raw.flatten(0,1).split(128):
        vals=[model(b)for model in models.values()]
        vals.extend(interventions(models["Current117"],b))
        out.append(torch.stack(vals,1))
    return torch.cat(out).unflatten(0,tuple(scale.shape)).double()*scale[...,None,None]


prepare=x.prepare


@torch.no_grad()
def run(root,i,home,key,device,dirname,clocks):
    torch.set_num_threads(2 if device=="cpu"else 1)
    start=time.time()
    records=[]
    net=x.anchor.anchor(home,i,device)
    obj={k:tune.models(home,i,k,key,device,dirname)for k in clocks}
    for name,d,g,h,q,y in dev.studies(home,gaps=(14,4),device=device):
        payload,r=prepare(h,q,g,net)
        for clock,models in obj.items():
            labels=tuple(models)+ALT
            pred=runset(models,payload,r)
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
