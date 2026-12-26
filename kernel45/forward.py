"""Emit immutable predictions for both previously used sensors."""
import torch
import numpy as np
from design43 import forward as F,records as R
from . import protocol as P,bounded,dual,evidence


def create(name,bank):
    assert name in P.FIT
    return (dual.Reader if name.startswith("Dual")else evidence.Reader)(bank,name)


def path(root,group,slot,key,clock):
    assert group in P.SIZES
    return root/"outputs"/group/str(slot)/(key+"_"+clock)


def check(data,key,n):
    names=P.columns(key)
    a=data["pred"]
    assert a.shape==(len(names),n,16)and a.dtype==np.float32
    if key in P.STATIC:
        assert set(data)=={"pred"}
    else:
        assert set(data)=={"pred","plan","confidence"}
        u=data["plan"]
        p=data["confidence"]
        assert p.shape==(n,2) and p.dtype==np.float32
        assert u.dtype==np.uint8 and u.shape==(len(names),n)and u.max()<=3
        if key in P.FEATURED:
            assert np.array_equal(u[0]//2,u[1]//2)
            for j in range(4):assert (u[2+j]==j).all()
            if key==P.PRIMARY:assert (u[6:]==u[0]).all()
            b=a[2+u[0].astype(int),np.arange(n)]
            np.testing.assert_allclose(a[0],b,atol=2.e-6,rtol=2.e-5)
    assert all(np.isfinite(x).all()for x in data.values())


def save(stem,key,n,data,meta):
    check(data,key,n)
    file=stem.with_suffix(".npz")
    stem.parent.mkdir(parents=True,exist_ok=True)
    if stem.with_suffix(".json").is_file():raise FileExistsError(stem)
    with file.open("wb")as f:np.savez(f,**data)
    r=dict(meta,key=key,file=R.checksum(file),rows=n,size=file.stat().st_size)
    R.put(stem.with_suffix(".json"),R.encode(r))


def read(stem,key,n,expected=None):
    p=stem.with_suffix(".npz")
    record=R.read(stem.with_suffix(".json"))
    assert record["key"]==key and record["rows"]==n
    if expected is not None:assert expected==record
    assert R.checksum(p)==record["file"] and p.stat().st_size==record["size"]
    with np.load(p,allow_pickle=False)as z:
        data={k:z[k]for k in z.files}
    check(data,key,n)
    return data,record


@torch.no_grad()
def predict(net,x,seed,chunk=512):
    net.eval()
    predictions=[]
    plans=[]
    times={}
    key=net.kind
    uniform=F.random_plans(len(x),seed,x.device)
    for name in P.columns(key):
        y,choices,odds=[],[],[]
        intervention=name in P.VARIANTS
        net.rule=name if intervention else "Learned"
        mode="Learned"if intervention else name
        start=F.sync(x.device)
        order,used=[],[]
        for g,f in zip(x.split(chunk),uniform.split(chunk)):
            pred,j,risk,_,ids,counter=F.endpoint(net,g,mode,f)
            y.append(pred)
            choices.append(j.to(torch.uint8))
            odds.append(risk)
            order.append(ids)
            used.append(torch.stack(counter.used,1))
        result=torch.cat(y)
        times[name]=F.sync(x.device)-start
        ix=torch.cat(order)
        assert torch.equal(ix,torch.cat(used))and ix.shape==(len(x),8)
        assert (torch.diff(ix.sort(-1).values,dim=1)>0).all()
        predictions.append(result)
        plans.append(torch.cat(choices))
        if name=="Learned":risk0=torch.cat(odds)
    net.rule="Learned"
    d=dict(pred=torch.stack(predictions).cpu().numpy(),plan=torch.stack(plans).cpu().numpy(),
           confidence=risk0.cpu().numpy())
    check(d,key,len(x))
    return d,times


@torch.no_grad()
def fit_fixed(bank,slot):
    key=P.CLASSICAL[slot%4]
    cap=(2,8)[slot//4]
    t=F.sync(bank.device)
    src=F.classical_data(bank)
    fn,count=bounded.train(src,key,cap)
    seconds=F.sync(bank.device)-t
    assert seconds<=P.BUDGET["limit"]
    return fn,dict(cap=cap,changed=count,fit=seconds,method=key)


@torch.no_grad()
def fixed(fn,x):
    t=F.sync(x.device)
    a=bounded.inputs(x)
    y=torch.cat([fn(v)for v in a.split(2048)])
    seconds=F.sync(x.device)-t
    return {"pred":y[None].cpu().numpy()},seconds
