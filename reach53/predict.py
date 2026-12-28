"""Label-free evaluation of the 99 observation cells. Atomic storage on shared disk."""
from pathlib import Path
import io
import sys
import time
import numpy as np
import torch

from . import protocol as p
from .archive import write, put, get, verify, stamp
from .measure import machine_batches, observe
from .kernel import KINDS, predict
from .schedule import bank, wait_lane
from .policy_fit import restored
from .budget import configure, clock, digest, purge
from .frames import bands
from .recoverable import TRIALS

RISK=(p.NOMINEE,p.CHALLENGER)
BATCH=128
MAIN=tuple(p.groups()["main"])


def dump(path,x):
    assert x.dtype in (np.float32,np.uint8) and np.isfinite(x).all()
    buf=io.BytesIO()
    np.save(buf,x,allow_pickle=False)
    write(path,buf.getvalue())
    return dict(file=path.name,sha=stamp(path),shape=list(x.shape),dtype=x.dtype.str)


def verified(folder,item,mmap="r"):
    f=folder/item["file"]
    if f.parent!=folder or stamp(f)!=item["sha"]:raise ValueError(f)
    a=np.load(f,allow_pickle=False,mmap_mode=mmap)
    assert list(a.shape)==item["shape"]and a.dtype.str==item["dtype"]
    return a


def already(meta,source):
    if not meta.is_file():return False
    q=get(meta)
    if q["source"]!=source:raise ValueError(("source changed",meta))
    for item in q["values"].values():verified(meta.parent,item)
    return True


def store(meta,source,values,**stats):
    files={k:dump(meta.with_name(meta.stem+"_"+k+".npy"),v)for k,v in values.items()}
    put(meta,dict(source=source,values=files,**stats))


def bundle(base,panel):
    if list(base.glob("*Answers*")):raise ValueError("inputs must be isolated")
    x,t=verify(base,panel)
    return x,t,stamp(base/f"{panel}Input.json")


def classical(dest,base,panel):
    x,t,source=bundle(base,panel)
    meta=dest/panel/"classical.json"
    if already(meta,source):return
    times=[]
    data={k:np.empty((len(p.CELLS),len(x),16),dtype="f")for k in KINDS}
    for j in range(len(p.CELLS)):
        q=observe(x,t,j,panel)
        start=time.perf_counter()
        a=predict(q.data,q.mask)
        times.append(time.perf_counter()-start)
        for k in KINDS:data[k][j]=a[k][:,q.lead]
    store(meta,source,data,seconds=times)
    print("classical",panel,round(sum(times),2),flush=True)


def outcomes(net,data,valid,lead,risk):
    if not risk:
        field=net(data,valid)
        return field.gather(1,lead[:,None,None].expand(-1,1,16)).squeeze(1),None
    raw,scale,info=net.estimate(data,valid)
    scale=scale*data[:,81:84,None]
    y=raw*scale
    idx=torch.arange(len(data),device=data.device)
    odds,gain,logvar=info[idx,lead].unbind(2)
    spread=scale[idx,lead]*torch.exp(logvar.clamp(-12.,9.)*.5)
    return y[idx,lead],torch.stack((odds.sigmoid(),gain.tanh(),spread),-1)


@torch.no_grad()
def multiplier(net,data,batch=BATCH):
    # A fixed horizon and all geometries of simulator stage 6. No target data.
    ratios=[]
    for x in data.split(batch):
        raw,scale,info=net.estimate(x[:,:77])
        e=x[:,77:93].double()-(raw*scale)[:,0].double()
        error=bands(e,net.public.unit.double()).sqrt()
        s=scale[:,0]*torch.exp(info[:,0,:,2].clamp(-12.,9.)*.5)
        ratios.append(error/s.double())
    a=torch.cat(ratios).cpu().numpy()
    assert np.isfinite(a).all()and a.shape==(len(data),3)
    return np.quantile(a,p.COVERAGE,axis=0).tolist()


def packaged(x,t,panel,device):
    # Preserve order and identical masks. Cache the public packets only.
    out=[]
    for js,data,mask,lead in machine_batches(x,t,panel):
        out.append((js,*(torch.as_tensor(a,device=device)for a in (data,mask,lead))))
    assert np.array_equal(np.concatenate([q[0]for q in out]),np.arange(len(p.CELLS)))
    return out


@torch.no_grad()
def read_batch(run,data,mask,lead,risk,batch=BATCH):
    if hasattr(run,"graph"):
        assert risk==run.risk and batch==run.batch
        return run.run(data,mask,lead)
    ys=[]
    rs=[]
    for i in range(0,len(data),batch):
        r=slice(i,i+batch)
        y,q=outcomes(run,data[r],mask[r],lead[r],risk)
        ys.append(y)
        if risk:rs.append(q)
    return torch.cat(ys),torch.cat(rs)if risk else None


@torch.no_grad()
def fields(net,packs,n,device,mult=None,batch=BATCH):
    y=np.empty((len(p.CELLS),n,16),dtype="f")
    aux=np.empty((len(MAIN),n,3,3),dtype="f")if mult is not None else None
    seconds=0.
    for js,data,mask,lead in packs:
        a=clock(device)
        v,r=read_batch(net,data,mask,lead,aux is not None,batch)
        seconds+=clock(device)-a
        y[js]=v.cpu().numpy().reshape(len(js),n,16)
        if aux is not None:
            r=r.reshape(len(js),n,3,3).cpu().numpy()
            for i,j in enumerate(js):
                if j in MAIN:aux[MAIN.index(j)]=r[i]
    if aux is not None:
        aux[...,2]*=np.asarray(mult)
        assert (aux[...,2]>=0.).all()
    return dict(pred=y,risks=aux)if aux is not None else dict(pred=y),seconds


def record(base,more,method,slot):
    folder=more if method in TRIALS else base
    weights=folder/"models"/f"{method}_{slot}.pt"
    item=get(weights.with_suffix(".json"))
    if item["file"]!=stamp(weights):raise ValueError(weights)
    return folder,item["file"]


def calibrate(dest,slot,base,more,device):
    q=bank(base/"banks",6,device=device,count=16)
    h=digest(q)
    results={}
    for method in RISK:
        folder,w=record(base,more,method,slot)
        for tick in p.MILESTONES:
            start=clock(device)
            meta=dest/"calibration"/f"{method}_{slot}_{tick}.json"
            if not meta.is_file():
                net=restored(folder,method,slot,tick,device)
                a=multiplier(net,q)
                put(meta,dict(file=w,bank=h,n=len(q),mult=a,horizon=0,
                              coverage=p.COVERAGE,seconds=clock(device)-start))
                del net
            d=get(meta)
            assert d["file"]==w and d["bank"]==h and d["n"]==len(q)
            results[method,tick]=d["mult"]
            print("calibrated",slot,method,tick,flush=True)
    return results


def evaluate(dest,slot,inputs,base,more,device="cuda"):
    mult=calibrate(dest,slot,base,more,device)
    from .graph import Forward
    cache={}
    for panel in p.NAMES:
        x,t,source=bundle(inputs,panel)
        start=clock(device)
        cache[panel]=(len(x),source,packaged(x,t,panel,device))
        print("prepared",panel,slot,len(x),round(clock(device)-start,3),flush=True)
    for method in p.NEURAL:
        root,w=record(base,more,method,slot)
        start=clock(device)
        for tick in p.MILESTONES:
            run=None
            for panel,(n,source,packets)in cache.items():
                meta=dest/panel/f"{method}_{slot}_{tick}.json"
                if already(meta,source):
                    assert get(meta)["weights"]==w
                    continue
                a=clock(device)
                new=run is None
                torch.cuda.reset_peak_memory_stats()
                if new:
                    net=restored(root,method,slot,tick,device)
                    run=Forward(net,method in RISK)
                    del net
                ready=clock(device)
                values,elapsed=fields(run,packets,n,device,mult.get((method,tick)))
                peak=torch.cuda.max_memory_allocated()
                store(meta,source,values,slot=slot,method=method,tick=tick,weights=w,
                      setup=ready-a,seconds=elapsed,batch=BATCH,peak=peak,
                      rows=len(p.CELLS)*n,total=clock(device)-a,graph=True,initialized=new)
                del values
            del run
        print("predicted",slot,method,round(clock(device)-start,2),flush=True)


def main(args):
    configure()
    dest=Path(args[0])
    if args[1]=="classical":
        for panel in args[3:]:
            assert panel in p.NAMES
            classical(dest,Path(args[2]),panel)
        return
    slot=int(args[1])
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    wait_lane(Path(args[2]),slot)
    evaluate(dest,slot,*map(Path,args[3:6]))
    print("end",slot,flush=True)


if __name__=="__main__":main(sys.argv[1:])
