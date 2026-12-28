"""Seal random, intact and contiguous outages before access to answers."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from .cut_plan import PANELS,TICKS,CONDITIONS,PRIMARY,packets,HISTORICAL
from .cut_fit import ARMS,Masked,BUDGET
from .budget import configure,clock,purge
from .archive import get,put,stamp
from .schedule import validate_record,seal_search
from .source import SEEDS
from .evaluate import await_fit
from .kernel import predict,KINDS
from .graph import Forward
from .predict import dump,verified,record
from .policy_fit import restored
from .small import old_state

NEURAL=ARMS+tuple("Old"+m for m in HISTORICAL)
METHODS=ARMS+KINDS
DIMS=(len(CONDITIONS),len(PRIMARY))


def src_key(src):
    assert not list(src.glob("*Answer*"))
    return stamp(src/"manifest.json")


def classical(dest,panel,src):
    key=src_key(src)
    folder=dest/"cpu"
    f=folder/(panel+".json")
    if f.exists():
        q=get(f)
        assert q["source"]==key
        for a in q["data"].values():verified(folder,a)
        return
    meta=get(src/"manifest.json")[panel]
    a={m:np.empty((*DIMS,meta["windows"],16),np.float32)for m in KINDS}
    times=[]
    for i,(x,v) in enumerate(packets(src,panel)):
        start=time.perf_counter()
        out=predict(x,v)
        times.append(time.perf_counter()-start)
        for m in KINDS:a[m][i//DIMS[1],i%DIMS[1]]=out[m][:,0]
    data={m:dump(folder/(panel+m+".npy"),x)for m,x in a.items()}
    put(f,dict(source=key,data=data,seconds=times))
    print("classic",panel,round(sum(times),2),flush=True)


def history(train,base,more,m,slot):
    if m in ARMS:
        home=train
        path=train/"models"/f"{m}_{slot}.pt"
        info=get(path.with_suffix(".json"))
        h=stamp(path)
        assert info["file"]==h and info["slot"]==slot
    else:
        assert m in NEURAL
        home,h=record(base,more,m[3:],slot)
    return home,h


def restore(home,k,slot,t,device):
    if k.startswith("Old"):return restored(home,k[3:],slot,t,device)
    net=Masked(k)
    net.load_state_dict(old_state(home/"models"/f"{k}_{slot}.pt","cpu")[t])
    return net.reader.to(device).eval()


def packet_batch(src,panel,device):
    d,v=map(np.concatenate,zip(*packets(src,panel)))
    return (torch.as_tensor(d,device=device),torch.as_tensor(v,device=device),
            torch.zeros(len(d),device=device,dtype=torch.long))


@torch.no_grad()
def lane(dest,i,train,src,base,more,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(train/f"lane{i}.log",i,timeout=27000)
    folder=dest/str(i)
    key=src_key(src)
    packed={p:packet_batch(src,p,device)for p in PANELS}
    for k in NEURAL:
        wall={}
        home,h=history(train,base,more,k,i)
        for tick in TICKS:
            q=folder/(tick+k+".json")
            if q.is_file():
                z=get(q)
                assert z["source"]==key and z["weights"]==h
                for obj in z["data"].values():verified(folder,obj)
                continue
            net=restore(home,k,i,tick,device)
            a=clock(device)
            fn=Forward(net,False)
            init=clock(device)-a
            data={}
            wall={}
            for p in PANELS:
                a=clock(device)
                y,_=fn.run(*packed[p])
                wall[p]=clock(device)-a
                out=y.cpu().numpy().reshape(*DIMS,-1,16)
                data[p]=dump(folder/(tick+k+p+".npy"),out)
            put(q,dict(slot=i,tick=tick,model=k,weights=h,source=key,setup=init,
                       seconds=wall,rows=sum(len(x[0])for x in packed.values()),data=data))
            del net,fn
        print("predict",k,i,round(sum(wall.values()),2),flush=True)
        if k in ("FLRONet","MaskedFNO"):purge()
    print("end",i,flush=True)


def seal(dest,train,src,base,more):
    meta=get(src/"manifest.json")
    key=src_key(src)
    cpus={}
    def check(p,folder,obj):
        shape=(*DIMS,meta[p]["windows"],16)
        out=verified(folder,obj)
        assert out.shape==shape and out.dtype==np.float32 and np.isfinite(out).all()
    for p in PANELS:
        desc=dest/"cpu"/(p+".json")
        z=get(desc)
        assert z["source"]==key and set(z["data"])==set(KINDS)
        for a in z["data"].values():check(p,dest/"cpu",a)
        cpus[p]=stamp(desc)
    rates=get(train/"rates.json")
    assert rates==seal_search(train,ARMS,save=False)
    ledger={}
    streams=set()
    bank=set()
    for i in range(8):
        group={}
        draws=set()
        for k in NEURAL:
            home,h=history(train,base,more,k,i)
            if k in ARMS:
                f=train/"models"/f"{k}_{i}.json"
                q=get(f)
                validate_record(q,k,SEEDS[i],rates[k]["lr"],*BUDGET)
                assert "A800" in q["stats"]["gpu"]
                bank.add(q["training"])
                draws.add(q["stats"]["draw"])
                group[k]=stamp(f)
            for tick in TICKS:
                f=dest/str(i)/(tick+k+".json")
                z=get(f)
                assert z["weights"]==h and z["source"]==key
                assert z["model"]==k and z["tick"]==tick and z["slot"]==i
                assert set(z["data"])==set(PANELS)
                for p,a in z["data"].items():check(p,f.parent,a)
                group[tick+k]=stamp(f)
        assert len(draws)==1
        streams.update(draws)
        ledger[str(i)]=group
    assert len(streams)==8 and len(bank)==1
    put(dest/"sealed.json",dict(manifest=key,bank=next(iter(bank)),classical=cpus,models=ledger,
                                rates=stamp(train/"rates.json")))
    print("sealed",stamp(dest/"sealed.json"),flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    if sys.argv[2]=="classic":classical(dest,sys.argv[3],Path(sys.argv[4]))
    elif sys.argv[2]=="seal":seal(dest,*map(Path,sys.argv[3:]))
    else:lane(dest,int(sys.argv[2]),*map(Path,sys.argv[3:]))
