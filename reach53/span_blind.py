"""Run and audit older-record decisions. This module never opens labels."""
import sys
from pathlib import Path
import numpy as np
import torch
from .archive import pack,get,put,stamp
from .span import (LAYOUTS,SELECTORS,READERS,Selector,Readout,public,purchase,INDEX)
from .span_fit import selected,CLOCKS,restore,old_state
from .budget import clock,configure
from .source import SEEDS
from .schedule import validate_record
from .evaluate import await_fit

PANELS=("Jump","Smoke","Shear","Thermal")
DECISIONS=SELECTORS+("Fixed",)
SIZE=256


def read(root,name,part):
    p=root/(name+part+".npz")
    key={"Public":"public","Options":"options"}[part]
    assert stamp(p)==get(root/"manifest.json")[name][key]
    with np.load(p,allow_pickle=False)as src:return dict(src)


def context(x,device):
    assert set(x)=={"pitch","layout","record","unit","clock","recent"}
    n=len(x["clock"])
    assert x["recent"].shape==(n,2,25)
    assert np.all(np.diff(x["clock"],axis=1)>0)
    recent=torch.as_tensor(x["recent"],device=device,dtype=torch.float32)
    stamp64=x["clock"]-x["clock"][:,-1:]
    t=torch.as_tensor(stamp64,device=device,dtype=torch.float32)
    out=recent.new_full((n,57),float("nan"))
    for k,layout in enumerate(LAYOUTS):
        idx=torch.as_tensor(np.flatnonzero(x["layout"]==k),device=device)
        if idx.numel():out[idx]=public(recent[idx],t[idx],layout)
    assert torch.isfinite(out).all() and (out[:,51]>0).all()
    return out


def batch(net,x):
    return torch.cat([net(w)for w in x.split(SIZE)],0)


def measured(net,x):
    # Median device-synchronized time for a full pass, including the last
    # partial batch. Warm-up, data loading and audits are not inference.
    net(x[:SIZE])
    times=[]
    for _ in range(3):
        start=clock(x.device)
        z=batch(net,x)
        times.append(clock(x.device)-start)
    assert torch.isfinite(z).all()
    return z,float(np.median(times))


def orders(x,policies,default):
    orders={}
    cost={}
    for k in SELECTORS:
        z,cost[k]=measured(policies[k],x)
        assert z.shape==(len(x),5)
        orders[k]=z.argmax(1)
    assert set(default)=={INDEX[l,0] for l in LAYOUTS}
    orders.update(selected(x,{},default))
    ids=torch.stack([orders[k] for k in DECISIONS],1)
    assert ids.min()>=0 and ids.max()<5
    return ids,cost


def bind(f,k,tick,factory,device):
    p=f/(k+".pt")
    assert stamp(p)==get(p.with_suffix(".json"))["sha"]
    return restore(factory,k,old_state(p,"cpu")[tick],device)


def predict(reader,x,values,ids):
    rows=torch.arange(len(x),device=x.device)
    def buy(a):
        return purchase(x,a,values[rows,a])
    y,cost=measured(reader,buy(ids[:,0]))
    # Record all candidate outputs for off-policy comparisons. A reader is
    # always called on exactly one choice. Verify the actual deployed call.
    z=torch.stack([batch(reader,buy(torch.full_like(rows,a)))for a in range(5)],1)
    assert torch.isfinite(z).all() and z.shape==(len(rows),5,16)
    delta=(y-z[rows,ids[:,0]]).abs().max().item()
    torch.testing.assert_close(y,z[rows,ids[:,0]],rtol=3.e-5,atol=1.e-7)
    return z,cost,delta


def positions(data,device):
    parts=[context(read(data,n,"Public"),device) for n in PANELS]
    return torch.cat(parts),[len(x)for x in parts]


def place(f,tick,x,device):
    fn=f/tick
    agents={k:bind(fn,k,tick,Selector,device)for k in SELECTORS}
    default={int(k):v for k,v in get(fn/"bank.json")["default"].items()}
    return orders(x,agents,default)


def local_check(f,slot):
    r=SEEDS[slot]+100000
    seen={}
    ids=[set(),set()]
    train=set()
    raw=set()
    for folder,tag,names in [(f,"reader",READERS)]+[(f/t,t,SELECTORS) for t in CLOCKS]:
        mid=tag!="reader"
        if mid:
            bank=get(folder/"bank.json")
            assert bank["reader"]==stamp(f/"History.pt") and bank["rows"]==294912
            raw.add(bank["raw"])
            seen[tag+"/bank"]=stamp(folder/"bank.json")
        for k in names:
            p=folder/(k+".json")
            z=get(p)
            if mid:
                validate_record(z,k,r+99000,.00054,24.,8192)
                assert z["bank"]==bank["bank"]
            else:
                validate_record(z,k,r,.00093,85.,16384)
                train.add(z["bank"])
            ids[int(mid)].add(z["stats"]["draw"])
            assert stamp(p.with_suffix(".pt"))==z["sha"]
            seen[tag+"/"+k]=stamp(p)
    assert all(len(s)==1 for s in (train,raw,*ids))
    return dict(seen=seen,training=next(iter(train)),raw=next(iter(raw)),
                samples=[next(iter(s))for s in ids])


@torch.inference_mode()
def run(dest,slot,train,data,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    await_fit(train/f"lane{slot}.log",slot,timeout=32400)
    f=train/str(slot)
    audit=local_check(f,slot)
    output=dest/str(slot)
    output.mkdir(exist_ok=True,parents=True)
    x,sizes=positions(data,device)
    order_files={}
    choices={}
    for t in CLOCKS:
        ids,cost=place(f,t,x,device)
        h=pack(output/(t+"Order.npz"),order=ids.cpu().numpy().astype(np.int8))
        choices[t]=ids
        order_files[t]=dict(order=h,cost=cost)
    put(output/"orders.json",dict(slot=slot,fit=audit,sizes=sizes,orders=order_files,
                                  manifest=stamp(data/"manifest.json")))
    print("ordered",slot,sizes,stamp(output/"orders.json"),flush=True)
    # Barrier across all 8 lanes. Only public inputs consumed up to this point.
    import time
    deadline=time.monotonic()+14400
    while not all((dest/str(i)/"orders.json").exists() for i in range(8)):
        if time.monotonic()>deadline:raise TimeoutError("orders")
        time.sleep(2.)
    files={str(i):stamp(dest/str(i)/"orders.json")for i in range(8)}
    values=torch.cat([torch.as_tensor(read(data,n,"Options")["options"],device=device)
                      for n in PANELS])
    assert values.shape==(len(x),5,25)
    summary={}
    for t in CLOCKS:
        for k in READERS:
            model=bind(f,k,t,Readout,device)
            z,seconds,delta=predict(model,x,values,choices[t])
            key=t+k
            h=pack(output/(key+".npz"),pred=z.cpu().numpy())
            summary[key]=dict(sha=h,seconds=seconds,max_difference=delta)
            del model,z
    put(output/"blind.json",dict(slot=slot,orders=files,results=summary,
                               gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    print("end",slot,flush=True)


def seal(dest,train,data):
    logs={str(i):stamp(dest/str(i)/"orders.json") for i in range(8)}
    fits=[]
    predictions={}
    for i in range(8):
        f=dest/str(i)
        o=get(f/"orders.json")
        p=get(f/"blind.json")
        assert o["slot"]==p["slot"]==i and o["manifest"]==stamp(data/"manifest.json")
        assert p["orders"]==logs
        assert o["sizes"]==[get(data/"manifest.json")[k]["windows"]for k in PANELS]
        fits.append(local_check(train/str(i),i))
        assert fits[-1]==o["fit"]
        assert set(p["results"])=={t+k for t in CLOCKS for k in READERS}
        for t in CLOCKS:
            assert o["orders"][t]["order"]==stamp(f/(t+"Order.npz"))
        for k,q in p["results"].items():
            assert q["sha"]==stamp(f/(k+".npz"))
        predictions[str(i)]=stamp(f/"blind.json")
    assert len({q["training"]for q in fits})==1
    assert len({q["raw"]for q in fits})==8
    for k in range(2):assert len({q["samples"][k]for q in fits})==8
    put(dest/"sealed.json",dict(orders=logs,predictions=predictions,
                                manifest=stamp(data/"manifest.json")))
    print("sealed",stamp(dest/"sealed.json"),flush=True)


if __name__=="__main__":
    folder,slot,train,source=sys.argv[1:]
    if slot=="seal":seal(Path(folder),Path(train),Path(source))
    else:run(Path(folder),int(slot),Path(train),Path(source))
