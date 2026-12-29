"""Jointly seal all 62 readers on simultaneous windows without target access."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from .archive import get,put,stamp
from .witness_plan import NEURAL,NAMES,PANELS,PRIMARY,TICKS,packets,KINDS
from .recoverable import TRIALS
from .source import SEEDS
from .schedule import (validate_record,seal_search,SEARCH,search_schedule,TUNESEEDS,label)
from .evaluate import await_fit
from .kernel import predict
from .budget import configure,clock,purge
from .graph import Forward
from .predict import dump,verified
from .policy_fit import restored
from .cut_blind import src_key


def root(train,base,more,k,extension=None):
    if extension is not None:
        if k in extension[1].ARMS:return extension[0]
        for home,arms in extension[2:]:
            if k in arms:return home
    return train if k in NAMES else more if k in TRIALS else base


def roster(extension):
    if extension is None:return NEURAL,PANELS
    return extension[1].NEURAL,extension[1].PANELS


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
    a={m:np.empty((len(PRIMARY),meta["windows"],16),np.float32) for m in KINDS}
    times=[]
    for j,(x,v) in enumerate(packets(src,panel)):
        start=time.perf_counter()
        out=predict(x,v)
        times.append(time.perf_counter()-start)
        for m in KINDS:a[m][j]=out[m][:,0]
    data={m:dump(folder/(panel+m+".npy"),x)for m,x in a.items()}
    put(f,dict(source=key,data=data,seconds=times))
    print("classic",panel,round(sum(times),2),flush=True)


def batch(src,panel,device):
    x,v=map(np.concatenate,zip(*packets(src,panel)))
    return (torch.as_tensor(x,device=device),torch.as_tensor(v,device=device),
            torch.zeros(len(x),device=device,dtype=torch.long))


@torch.no_grad()
def lane(dest,i,train,src,base,more,device="cuda",extension=None):
    names,panels=roster(extension)
    last=train if extension is None else extension[0]
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(last/f"lane{i}.log",i,timeout=27000)
    folder=dest/str(i)
    key=src_key(src)
    packed={p:batch(src,p,device) for p in panels}
    for k in names:
        home=root(train,base,more,k,extension)
        h=stamp(home/"models"/f"{k}_{i}.pt")
        for tick in TICKS:
            q=folder/(tick+k+".json")
            if q.is_file():
                z=get(q)
                assert z["source"]==key and z["weights"]==h
                for obj in z["data"].values():verified(folder,obj)
                continue
            net=restored(home,k,i,tick,device)
            a=clock(device)
            fn=Forward(net,False)
            init=clock(device)-a
            data={}
            wall={}
            for p in panels:
                a=clock(device)
                y,_=fn.run(*packed[p])
                wall[p]=clock(device)-a
                out=y.cpu().numpy().reshape(len(PRIMARY),-1,16)
                data[p]=dump(folder/(tick+k+p+".npy"),out)
            put(q,dict(slot=i,tick=tick,model=k,weights=h,source=key,setup=init,
                       seconds=wall,rows=sum(len(x[0])for x in packed.values()),data=data))
            del net,fn
        print("predict",k,i,flush=True)
        if k in ("FLRONet","MaskedFNO"):purge()
    print("end",i,flush=True)


def search_record(train,base,more,extension=None):
    neural,_=roster(extension)
    banks=set()
    valid=set()
    streams={r:set() for r in TUNESEEDS}
    rates={}
    hashes={}
    banks_by_stage=[(base,SEARCH),(more,TRIALS),(train,NAMES)]
    if extension is not None:
        banks_by_stage.extend(extension[2:])
        banks_by_stage.append((extension[0],extension[1].ARMS))
    for home,names in banks_by_stage:
        choice=seal_search(home,names,save=False)
        assert choice==get(home/"rates.json")
        rates.update(choice)
        for slot,agenda in enumerate(search_schedule(names)):
            for m,r,lr in agenda:
                k=label(m,r,lr)
                f=home/"search"/(k+".json")
                q=get(f)
                assert q["slot"]==slot
                banks.add(q["training"])
                valid.add(q["validation"])
                streams[r].add(q["stats"]["draw"])
                hashes[k]=stamp(f)
    assert set(rates)==set(neural)and len(hashes)==len(neural)*6
    assert len(valid)==len(banks)==1 and all(len(z)==1 for z in streams.values())
    return rates,dict(training=next(iter(banks)),validation=next(iter(valid)),
                      draws={str(r):next(iter(v)) for r,v in streams.items()},search=hashes)


def seal(dest,train,src,base,more,extension=None):
    names,panels=roster(extension)
    meta=get(src/"manifest.json")
    key=src_key(src)
    cpus={}
    def check(p,folder,obj):
        shape=(len(PRIMARY),meta[p]["windows"],16)
        out=verified(folder,obj)
        assert out.shape==shape and out.dtype==np.float32 and np.isfinite(out).all()
    for p in panels:
        desc=dest/"cpu"/(p+".json")
        z=get(desc)
        assert z["source"]==key and set(z["data"])==set(KINDS)
        for a in z["data"].values():check(p,dest/"cpu",a)
        cpus[p]=stamp(desc)
    rates,tune=search_record(train,base,more,extension)
    ledger={}
    streams=set()
    bank=set()
    for i in range(8):
        group={}
        draws=set()
        for k in names:
            home=root(train,base,more,k,extension)
            f=home/"models"/f"{k}_{i}.json"
            q=get(f)
            h=stamp(f.with_suffix(".pt"))
            assert q["slot"]==i and h==q["file"]
            validate_record(q,k,SEEDS[i],rates[k]["lr"],135.,16384)
            assert "A800" in q["stats"]["gpu"]
            bank.add(q["training"])
            draws.add(q["stats"]["draw"])
            group[k]=stamp(f)
            for tick in TICKS:
                f=dest/str(i)/(tick+k+".json")
                z=get(f)
                assert z["weights"]==h and z["source"]==key
                assert z["model"]==k and z["tick"]==tick and z["slot"]==i
                assert set(z["data"])==set(panels)
                for p,a in z["data"].items():check(p,f.parent,a)
                group[tick+k]=stamp(f)
        assert len(draws)==1
        streams.update(draws)
        ledger[str(i)]=group
    assert len(streams)==8 and len(bank)==1
    put(dest/"sealed.json",dict(manifest=key,bank=next(iter(bank)),classical=cpus,models=ledger,
                                tuned=tune,rates=rates))
    print("sealed",stamp(dest/"sealed.json"),flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    if sys.argv[2]=="classic":classical(dest,sys.argv[3],Path(sys.argv[4]))
    elif sys.argv[2]=="seal":seal(dest,*map(Path,sys.argv[3:]))
    else:lane(dest,int(sys.argv[2]),*map(Path,sys.argv[3:]))
