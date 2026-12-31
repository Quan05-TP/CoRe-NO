"""Matched readout and structural interventions, old studies only."""
from pathlib import Path
import time,sys,torch
from . import opened80 as dev,choose118 as tune,reader117 as x,control118 as d
from .registry import ar,save,table


ALT=()


def runset(models,raw,scale):
    out=[]
    for b in raw.flatten(0,1).split(128):
        out.append(torch.stack([model(b)for model in models.values()],1))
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
