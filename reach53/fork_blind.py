"""Commit orders across all seeds, then predictions in a separate process."""
import sys
from pathlib import Path
import numpy as np
import torch
from .archive import get,put,stamp,pack
from .fork_plan import (BUDGET,ORDERS,LAYOUTS,TICKS,READERS,LEARNED,public,
                        open_set,PANELS,options,encode_common,purchase,NOMINEE)
from .fork_fit import policies,check,token
from .fork import geometry,variation,unit
from .array_blind import latency,batch
from .budget import configure
from .evaluate import await_fit
from .policy_fit import restored
from .small import old_state


def inputs(src):
    rows=[]
    for p in PANELS:
        q=public(src,p)
        rows.extend(encode_common(q["x"],q["t"],j)for j in range(len(LAYOUTS)))
    return np.concatenate(rows)


def extra(src,bought):
    rows=[]
    for p in PANELS:
        assert stamp(bought/(p+"Options.npz"))==get(src/"manifest.json")[p]["options"]
        v=open_set(bought,p,"options")["options"]
        rows.extend(options(v,j)for j in range(len(LAYOUTS)))
    return np.concatenate(rows)


def validate(train,base,i):
    root=train/str(i)
    source=get(root/"support.json")
    assert source["rows"]==307200
    files={}
    draws=set()
    for reader in READERS:
        for t in TICKS:
            home=root/(reader+"_"+t)
            b=get(home/"bank.json")
            assert b["reader"]==stamp(base/"models"/f"{reader}_{i}.pt")
            assert b["support"]==source["sha"] and b["tick"]==t and b["rows"]==source["rows"]
            assert len(b["fixed"])==6 and all(a in (0,1) for a in b["fixed"])
            files[home.name]=stamp(home/"bank.json")
            for k in LEARNED:
                f=home/(k+".json")
                draws.add(check(f,k,token(i),b["sha"]))
                files[home.name+"/"+k]=stamp(f)
    assert len(draws)==1
    return dict(files=files,draw=next(iter(draws)),support=stamp(root/"support.json"))


def common_key(src):
    assert not list(src.glob("*Answer*"))and not list(src.glob("*Options*"))
    return stamp(src/"manifest.json")


def decide(x,nets,default):
    choices={}
    seconds={}
    for k in LEARNED:
        s,seconds[k]=latency(nets[k],x)
        choices[k]=(s>0).long()
    z=torch.zeros(len(x),dtype=torch.long,device=x.device)
    choices.update(Mid=z,Past=z+1,Source=default[geometry(x)],Variation=variation(x))
    a=torch.stack([choices[k]for k in ORDERS],1)
    # Save predictions of leverage before observing either option.
    features=batch(nets[NOMINEE].features,x)
    v=torch.nn.functional.softplus(features[:,1])*(unit(x)+.01)
    d=v*(2*features[:,0].sigmoid()-1.)
    return a,torch.stack([v,d],1),seconds


@torch.inference_mode()
def lane(dest,i,train,src,base,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(train/f"lane{i}.log",i,timeout=27000)
    key=common_key(src)
    proof=validate(train,base,i)
    x=torch.as_tensor(inputs(src),device=device)
    out={}
    d=dest/str(i)
    for name in READERS:
        for tick in TICKS:
            fn,default=policies(train/str(i)/(name+"_"+tick),tick,device)
            a,v,elapsed=decide(x,fn,default)
            z=tick+name
            out[z]=dict(seconds=elapsed,sha=pack(d/(z+"Order.npz"),order=a.cpu().numpy().astype(np.int8),
                                                 leverage=v.cpu().numpy()))
            del fn
    put(d/"orders.json",dict(manifest=key,proof=proof,records=out,rows=len(x),slot=i))
    print("end",i,flush=True)


def order_seal(dest,train,src,base):
    files={}
    key=common_key(src)
    n=len(inputs(src))
    for i in range(8):
        d=dest/str(i)
        f=d/"orders.json"
        meta=get(f)
        assert meta["manifest"]==key and meta["proof"]==validate(train,base,i)
        assert meta["slot"]==i and meta["rows"]==n
        for k in READERS:
            for tick in TICKS:
                p=d/(tick+k+"Order.npz")
                assert stamp(p)==meta["records"][tick+k]["sha"]
                with np.load(p,allow_pickle=False)as z:
                    order=z["order"]
                    u=z["leverage"]
                assert order.shape==(n,len(ORDERS))and np.isin(order,[0,1]).all()
                assert u.shape==(n,2)and np.isfinite(u).all()
                assert np.all((u[:,0]>=0)&(np.abs(u[:,1])<=u[:,0]+1.e-6))
                assert (order[:,ORDERS.index("Mid")]==0).all() and (order[:,ORDERS.index("Past")]==1).all()
        files[str(i)]=stamp(f)
    put(dest/"locked.json",dict(manifest=key,files=files,rows=n))
    print("locked",stamp(dest/"locked.json"),flush=True)


@torch.inference_mode()
def predict(dest,i,train,src,base,bought,h,device="cuda"):
    configure()
    assert stamp(dest/"locked.json")==h
    d=dest/str(i)
    lock=get(dest/"locked.json")
    assert lock["manifest"]==common_key(src)
    assert lock["files"][str(i)]==stamp(d/"orders.json")
    assert get(d/"orders.json")["proof"]==validate(train,base,i)
    assert not list(bought.glob("*Answer*"))
    x=torch.as_tensor(inputs(src),device=device)
    opt=torch.as_tensor(extra(src,bought),device=device)
    rows=torch.arange(len(x),device=device)
    meta={}
    for reader in READERS:
        for tick in TICKS:
            name=tick+reader
            f=d/(name+"Order.npz")
            assert stamp(f)==get(d/"orders.json")["records"][name]["sha"]
            with np.load(f,allow_pickle=False)as doc:
                a=torch.as_tensor(doc["order"][:,ORDERS.index(NOMINEE)],device=device,dtype=torch.long)
            m=restored(base,reader,i,tick,device)
            fn=lambda x:m(x)[:,0]
            paid=purchase(x,opt[rows,a],a)
            z,elapsed=latency(fn,paid)
            y=torch.stack([batch(fn,purchase(x,opt[:,j],torch.full_like(a,j)))for j in (0,1)],1)
            diff=(z-y[rows,a]).abs().max()
            torch.testing.assert_close(z,y[rows,a],atol=1.e-6,rtol=5.e-5)
            meta[name]=dict(sha=pack(d/(name+"Read.npz"),pred=y.cpu().numpy()),
                            seconds=elapsed,maximum=float(diff),reader=stamp(base/"models"/f"{reader}_{i}.pt"))
            del m
    put(d/"reads.json",dict(locked=h,slot=i,records=meta))
    print("end",i,flush=True)


def seal(dest,train,src,base,bought,h):
    order_seal(dest,train,src,base)
    assert stamp(dest/"locked.json")==h
    n=get(dest/"locked.json")["rows"]
    opt=extra(src,bought)
    assert opt.shape==(n,2,25)
    files={}
    for i in range(8):
        d=dest/str(i)
        z=get(d/"reads.json")
        assert z["locked"]==h and z["slot"]==i
        for k in READERS:
            for t in TICKS:
                r=z["records"][t+k]
                f=d/(t+k+"Read.npz")
                assert stamp(f)==r["sha"] and stamp(base/"models"/f"{k}_{i}.pt")==r["reader"]
                with np.load(f,allow_pickle=False)as doc:
                    assert doc["pred"].shape==(n,2,16)and np.isfinite(doc["pred"]).all()
        files[str(i)]=stamp(d/"reads.json")
    put(dest/"sealed.json",dict(locked=h,files=files))
    print("sealed",stamp(dest/"sealed.json"),flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="lock":order_seal(dest,*map(Path,sys.argv[3:]))
    elif mode=="seal":seal(dest,*map(Path,sys.argv[3:-1]),sys.argv[-1])
    elif mode=="purchase":predict(dest,int(sys.argv[3]),*map(Path,sys.argv[4:-1]),sys.argv[-1])
    else:lane(dest,int(mode),*map(Path,sys.argv[3:]))
