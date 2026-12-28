"""A blind purchase commits all policies before testing any stencil."""
from pathlib import Path
import time,sys
import numpy as np
import torch
from .archive import stamp,pack,get,put
from .evaluate import await_fit
from .budget import configure,clock
from .array_fit import LEARNERS,CLOCKS,STAGE1,STAGE2,load,models
from .array_plan import K,NAMES,FIXED,GAPS,table,purchase
from .array_reader import ARMS,DECIDE
from .array_bend import select
from .source import SEEDS,INDEX
from .schedule import validate_record
from .policy_fit import restored
from .protocol import NEURAL,ALL
from .recoverable import TRIALS
from .kernel import KINDS,predict

PANELS=("Wave","Rolls","Plume")
CHOICES=DECIDE+("Fixed",)
BATCH=256


def data(source,part):
    fields=[]
    metadata=get(source/"manifest.json")
    for name in PANELS:
        p=source/(name+part.title()+".npz")
        assert stamp(p)==metadata[name][part]
        with np.load(p,allow_pickle=False)as q:
            v=q[part]
            assert len(v)==metadata[name]["windows"]
            fields.append(v)
    return np.concatenate(fields)


def audit(train,i):
    folder=train/str(i)
    seed=SEEDS[i]+283000
    models={}
    keys=[set(),set()]
    draws=[set(),set()]
    def run(f,kind,selector,token=None):
        p=f/(kind+".json")
        r=get(p)
        timecap,steps,lr=STAGE2 if selector else STAGE1
        validate_record(r,kind,seed+9000*selector,lr,timecap,steps)
        assert r["sha"]==stamp(p.with_suffix(".pt")) and "A800" in r["gpu"]
        if token is not None:assert r["bank"]==token
        else:keys[0].add(r["bank"])
        draws[selector].add(r["stats"]["draw"])
        models[p.relative_to(folder).as_posix()]=stamp(p)
    for k in ARMS:run(folder,k,0)
    for reader in LEARNERS:
        for t in CLOCKS:
            f=folder/(reader+"_"+t)
            b=get(f/"bank.json")
            assert b["reader"]==stamp(folder/(reader+".pt"))
            assert len(b["fixed"])==3 and all(0<=j<K for j in b["fixed"])
            assert b["rows"]==147456
            keys[1].add(b["support"])
            models[(f/"bank.json").relative_to(folder).as_posix()]=stamp(f/"bank.json")
            for k in DECIDE:run(f,k,1,b["bank"])
    assert all(len(x)==1 for x in keys+draws)
    return dict(models=models,keys=[next(iter(x)) for x in keys],
                draws=[next(iter(x))for x in draws])


def back(x,values):
    # Convert the complete purchase to the exact original station order.
    out=torch.empty((len(x),77),device=x.device)
    raw=torch.cat([x[:,:48],values],1)
    for k,(g,layout) in enumerate(zip(GAPS,FIXED)):
        z={tuple(q):j for j,q in enumerate(table(g)[0])}
        idx=torch.tensor([z[i,j,t]for t in layout.times()for i,j in layout.xy()],device=x.device)
        keep=x[:,48]==k
        out[keep,:75]=raw[keep].index_select(1,idx)
        out[keep,75]=INDEX[layout,0]
    out[:,76]=x[:,49]
    return out


def batch(fn,x):
    return torch.cat([fn(b) for b in x.split(BATCH)])


def latency(fn,x):
    fn(x[:BATCH])
    times=[]
    for _ in range(3):
        start=clock(x.device)
        result=batch(fn,x)
        times.append(clock(x.device)-start)
    assert torch.isfinite(result).all()
    return result,float(np.median(times))


def choices(x,policies,default):
    cost={}
    selected={}
    for k in DECIDE:
        z,cost[k]=latency(policies[k],x)
        selected[k]=z.argmax(1)
    selected.update(select({},x,default))
    order=torch.stack([selected[k]for k in CHOICES],1)
    assert order.min()>=0 and order.max()<K
    return order,cost


def forward(reader,x,options,order):
    rows=torch.arange(len(x),device=x.device)
    def paid(act):
        return purchase(x,act,options[rows,act])
    value,cost=latency(reader,paid(order))
    y=torch.stack([batch(reader,paid(torch.full_like(order,i)))for i in range(K)],1)
    chosen=y[rows,order]
    assert torch.isfinite(y).all()
    torch.testing.assert_close(chosen,value,rtol=3.e-5,atol=1.e-7)
    return y.cpu().numpy(),cost,float((chosen-value).abs().max())


def reference(x,tick,slot,base,more):
    p=x.detach().cpu().numpy()
    out={}
    info={}
    for k in NEURAL:
        folder=more if k in TRIALS else base
        net=restored(folder,k,slot,tick,x.device)
        value,cost=latency(lambda a:net(a)[:,0],x)
        out[k]=value.cpu().numpy()
        info[k]=dict(sha=stamp(folder/"models"/f"{k}_{slot}.pt"),seconds=cost)
        del net
    classical={k:np.empty((len(x),16),dtype=np.float32)for k in KINDS}
    for layout in FIXED:
        mask=p[:,75]==INDEX[layout,0]
        out_k=predict(p[mask],np.ones((int(mask.sum()),75),bool))
        for k in KINDS:classical[k][mask]=out_k[k][:,0]
    out.update(classical)
    assert set(out)==set(ALL)
    return out,info


@torch.inference_mode()
def run(dest,slot,train,source,base,more,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    await_fit(train/f"lane{slot}.log",slot,timeout=32400)
    f=dest/str(slot)
    f.mkdir(exist_ok=True,parents=True)
    fit=train/str(slot)
    attestation=audit(train,slot)
    x=torch.tensor(data(source,"public"),device=device)
    assert x.shape[1]==50 and torch.isfinite(x).all()
    orders={}
    pricing={}
    for t in CLOCKS:
        for k in LEARNERS:
            name=t+k
            _,s,d=load(fit,t,k,device)
            q,c=choices(x,s,d)
            orders[name]=q
            pricing[name]=dict(seconds=c,sha=pack(f/(name+"Order.npz"),
                                                  order=q.cpu().numpy().astype(np.int8)))
    token=stamp(source/"manifest.json")
    put(f/"orders.json",dict(slot=slot,manifest=token,models=attestation,policies=pricing))
    print("signed",slot,stamp(f/"orders.json"),flush=True)
    deadline=time.monotonic()+10800
    while not all((dest/str(i)/"orders.json").is_file()for i in range(8)):
        if time.monotonic()>deadline:raise TimeoutError("orders")
        time.sleep(2.)
    signed={str(i):stamp(dest/str(i)/"orders.json")for i in range(8)}
    options=torch.tensor(data(source,"options"),device=device)
    assert options.shape==(len(x),K,27)
    meta={}
    b=back(x,options[:,0])
    for t in CLOCKS:
        for k in ARMS:
            reader=models(fit,k,t,device)
            selected=orders[t+(k if k in LEARNERS else LEARNERS[0])][:,0]
            y,seconds,delta=forward(reader,x,options,selected)
            tag=t+k
            meta[tag]=dict(seconds=seconds,max_delta=delta,sha=pack(f/(tag+".npz"),response=y))
            print("saved",tag,flush=True)
        result,stats=reference(b,t,slot,base,more)
        tag=t+"References"
        meta[tag]=dict(model=stats,sha=pack(f/(tag+".npz"),**result))
    put(f/"blind.json",dict(slot=slot,orders=signed,records=meta))
    print("end",slot,flush=True)


def seal(dest,train,source):
    logs={str(i):stamp(dest/str(i)/"orders.json")for i in range(8)}
    meta={}
    checks=[]
    for i in range(8):
        f=dest/str(i)
        q=get(f/"orders.json")
        p=get(f/"blind.json")
        assert p["orders"]==logs and p["slot"]==q["slot"]==i
        assert q["manifest"]==stamp(source/"manifest.json")
        checks.append(audit(train,i))
        assert checks[-1]==q["models"]
        for t in CLOCKS:
            for k in LEARNERS:
                assert q["policies"][t+k]["sha"]==stamp(f/(t+k+"Order.npz"))
            for k in ARMS+("References",):
                assert p["records"][t+k]["sha"]==stamp(f/(t+k+".npz"))
        meta[str(i)]=stamp(f/"blind.json")
    assert len(set(c["keys"][0]for c in checks))==1
    assert len(set(c["keys"][1]for c in checks))==8
    for j in range(2):assert len(set(c["draws"][j]for c in checks))==8
    put(dest/"sealed.json",dict(orders=logs,predictions=meta,manifest=stamp(source/"manifest.json")))
    print("sealed",stamp(dest/"sealed.json"),flush=True)


if __name__=="__main__":
    dest,slot,train,source,*others=sys.argv[1:]
    if slot=="seal":seal(Path(dest),Path(train),Path(source))
    else:run(Path(dest),int(slot),Path(train),Path(source),*map(Path,others))
