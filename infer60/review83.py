"""Development-only test of signed exterior residual transfer."""
from pathlib import Path
import sys,time,torch
from . import opened80 as dev,inputs83 as ip,transfer83 as tr,choose83 as tune
from .registry import ar,table,save

ALT=("Negative83","Muted83","BackwardLag83","DoubleLag83","Shuffled83","ZeroLag83")


def interventions(net,x):
    assert net.name=="Innovation83"
    mode=net.mode.clone()
    order=net.order.clone()
    period=net.time.clone()
    try:
        net.mode[5]=-1.
        minus=net(x)
        net.mode[5]=0.
        zero=net(x)
        net.mode.copy_(mode)
        net.time.fill_(-1.)
        backward=net(x)
        net.time.fill_(2.)
        forward=net(x)
        net.time.copy_(period)
        net.order.copy_(order.reshape(4,5)[:,[0,3,1,4,2]].reshape(-1))
        scramble=net(x)
        net.order.copy_(order)
        net.time.zero_()
        same=net(x)
    finally:
        net.mode.copy_(mode)
        net.order.copy_(order)
        net.time.copy_(period)
    return [minus,zero,backward,forward,scramble,same]


def runset(models,raw,scale,ablate=True):
    out=[]
    for x in raw.flatten(0,1).split(128):
        z=[model(x)for model in models.values()]
        if ablate:z.extend(interventions(models["Innovation83"],x))
        out.append(torch.stack(z,1))
    return torch.cat(out).unflatten(0,tuple(scale.shape)).double()*scale[...,None,None]


def prepare(h,q,g):
    return tuple(map(torch.cat,zip(*[ip.compose(a,b,g)for a,b in zip(h.split(32),q.split(32))])))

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
