"""Read paid packets using the committed selectors and weights. No target path."""
from dataclasses import dataclass
from pathlib import Path
import time,sys,io
import numpy as np
import torch
from . import archive as ar
from .aperture import COMMON,PRICE,N,GAPS,CORE,design,NAMES,make_packet
from .aperture_fit import CLOCKS
from .horizon_readers import ALL
from .horizon_train import reader
from .horizon_data import PANELS,WINDOWS
from .horizon_orders import get_pilot,verify
from .horizon_policy import POLICY,ORDERS
from .budget import configure,clock
from .evaluate import await_fit
from .rim_invert import MANIFOLD
from .kernel import KINDS

LINEAR=KINDS+MANIFOLD+("Trace","TraceJ0")
READERS=ALL+LINEAR


@dataclass(frozen=True)
class Study:
    panels:tuple
    windows:tuple
    models:tuple
    choices:tuple
    policies:tuple
    load:object

    @property
    def readers(self):return self.models+LINEAR


STANDARD=Study(PANELS,WINDOWS,ALL,ORDERS,POLICY,reader)


def packet(pilot,block,j,action):
    # Each call is stateless. One pilot and one action only. No identifier or sample index.
    assert pilot.ndim==2 and pilot.shape[1]==COMMON+2
    assert block.shape==(len(pilot),PRICE)and 0<=action<N
    assert np.all(pilot[:,COMMON]==j)and (pilot[:,-1]>0.).all()
    x=np.concatenate((pilot[:,:COMMON],block),1)
    return make_packet(x,action,GAPS[j],pilot[:,-1])


def confirm(folder,pilot,key,study=STANDARD):
    assert ar.stamp(folder/"locked.json")==key
    m=ar.get(folder/"locked.json")
    assert ar.stamp(pilot/"pilot.json")==m["pilot"]and m["readers"]==list(study.models)
    assert m["orders"]==list(study.choices)and m["policies"]==list(study.policies)
    return m


def inputs(pilot,extras,panel,study=STANDARD):
    a=get_pilot(pilot,panel,study.panels,study.windows)
    h=ar.stamp(extras/(panel+".npz"))
    t=ar.load(extras/(panel+".npz"),h)
    assert set(t)=={"x"}
    b=t["x"]
    assert b.shape==(3,len(a[0]),N,PRICE)and np.isfinite(b).all()
    return a,b,h


def packets(a,b):
    g,n,d=a.shape
    z=np.stack([np.stack([packet(a[j],b[j,:,k],j,k)for k in range(N)],1)for j in range(g)])
    assert z.shape==(g,n,N,77)
    return z.reshape(-1,77)


def save(path,y):
    assert np.isfinite(y).all() and y.dtype==np.float32
    data=io.BytesIO()
    np.save(data,y,allow_pickle=False)
    v=data.getvalue()
    ar.write(path,v)
    return ar.sha(v)


def file(root,slot,tick,name,p,study=STANDARD):
    if name in LINEAR:return root/"reference"/(p+"_"+name+".npy")
    assert name in study.models and tick in CLOCKS
    return root/tick/str(slot)/(p+"_"+name+".npy")


def shape(p,study=STANDARD):return (len(GAPS),study.windows[study.panels.index(p)],N,16)


@torch.no_grad()
def run(dest,slot,orders,key,pilot,extras,home,study=STANDARD):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.48)
    info=confirm(orders,pilot,key,study)["runs"][slot]
    assert info["slot"]==slot
    records={}
    panels={}
    for p in study.panels:
        a,b,h=inputs(pilot,extras,p,study)
        panels[p]=torch.from_numpy(packets(a,b)).cuda()
        records[p]=h
    for tick in CLOCKS:
        assert info["stage"][tick]["files"]==verify(orders/tick/str(slot),False,study.panels,study.windows,study.choices,study.policies)
        for name in study.models[slot:]+study.models[:slot]:
            out=dest/tick/str(slot)/(name+".json")
            start=clock("cuda")
            net,m=study.load(home,name,slot,tick)
            assert info["reader"][name]["file"]==m["file"]
            if out.exists():
                q=ar.get(out)
                assert q["reader"]==m["file"]and q["order"]==key and q["input"]==records
                assert all(q["outputs"][p]==ar.stamp(file(dest,slot,tick,name,p,study))for p in study.panels)
                del net
                continue
            got={}
            for p,d in panels.items():
                r=torch.cat([net(x)for x in d.split(768)]).cpu().numpy().reshape(shape(p,study))
                got[p]=save(file(dest,slot,tick,name,p,study),r)
            elapsed=clock("cuda")-start
            ar.put(out,dict(slot=slot,name=name,clock=tick,reader=m["file"],order=key,
                            input=records,outputs=got,seconds=elapsed))
            print("predict",slot,tick,name,round(elapsed,3),flush=True)
            del net
    print("end",slot,flush=True)


def kernels(v,plan):
    from .continuation import solve,WIDTHS
    from .kernel import by_prior,priors
    # Every station has the latest two samples. Compare length scales
    # using leave-one-station-out errors for each available consecutive pair.
    groups={}
    for i,(a,b,t)in enumerate(plan):groups.setdefault((a,b),{})[t]=i
    xy=np.asarray(list(groups))
    latest=None
    crit=[]
    histories=[]
    for t in range(-3,1):
        who=[j for j,w in enumerate(groups.values())if t-1 in w and t in w]
        if not who:continue
        q=[list(groups.values())[i]for i in who]
        m=v[:,[a[t]for a in q]]-v[:,[a[t-1]for a in q]]
        histories.append((np.asarray(who),m))
    unit=np.concatenate([x[1]for x in histories],1)
    unit=np.sqrt((unit**2).mean(-1,keepdims=True)).clip(min=1.e-14)
    rec=[]
    net=np.asarray(CORE)
    for r in WIDTHS:
        score=0.
        for ids,h in histories:
            weights,loo,_,var=solve(xy[ids],net,r,.003)
            z=h/unit
            score+=(((z@loo-z)**2)/var+np.log(var)).sum(-1)
        assert len(ids)==len(xy)
        latest=h
        rec.append(h@weights)
        crit.append(score/sum(len(m)for m,_ in histories))
    c=np.stack(crit,1)
    rec=np.stack(rec,1)
    p=np.exp(-.5*(c-c.min(1,keepdims=True))*len(xy))
    p/=p.sum(1,keepdims=True)
    nearest=np.linalg.norm(net[:,None]-xy[None],axis=2).argmin(1)
    plan=plan.astype("d")
    plan[:,:2]+=.5
    u,w=by_prior(v,priors(plan))
    return dict(Zero=np.zeros_like(u[:,0]),Nearest=latest[:,nearest],
                AKR=(rec*p[:,:,None]).sum(1),Kriging=rec[np.arange(len(v)),c.argmin(1)],
                LawMean=u[:,0],LawBest=w[:,0])


def traces(v,plan):
    from interval46 import trace
    from .trace_replay import normalized
    h=plan.copy()
    h[:,:2]+=10
    idx=np.lexsort((h[:,1],h[:,0],h[:,2]))
    sites=tuple(map(tuple,h[idx]))
    z=v-v.mean(1,keepdims=True)
    unit=(z*z).mean(1,keepdims=True).clip(min=1.e-16)**.5
    z=z/unit
    out={}
    for name in ("Trace","TraceJ0"):
        table=trace._prepare(sites,name=="TraceJ0",0)
        assert all(np.isfinite(q).all()for q in table[:4])
        out[name]=np.concatenate([normalized(z[i:i+160],idx,table)for i in range(0,len(v),160)])*unit
    return out


def references(v,plan):
    from .aperture_linear import law
    from .rim_invert import predict
    assert v.ndim==2 and v.shape[1]==75 and plan.shape==(75,3)
    out=kernels(v.astype("d"),plan)
    out.update(predict(v,law(plan)))
    out.update(traces(v.astype("d"),plan))
    assert tuple(out)==LINEAR and all(q.shape==(len(v),16)and np.isfinite(q).all()for q in out.values())
    return out


def linear(dest,idx,orders,key,pilot,extras,study=STANDARD):
    configure()
    confirm(orders,pilot,key,study)
    p=study.panels[idx]
    a,b,h=inputs(pilot,extras,p,study)
    z={name:np.empty(shape(p,study),dtype="f")for name in LINEAR}
    start=time.monotonic()
    for j,g in enumerate(GAPS):
        for k,plan in enumerate(design(g)):
            v=packet(a[j],b[j,:,k],j,k)[:,:75]
            for name,data in references(v,plan).items():z[name][j,:,k]=data
        print("computed",p,g,round(time.monotonic()-start,3),flush=True)
    hashes={name:save(file(dest,0,"",name,p),pred)for name,pred in z.items()}
    ar.put(dest/"reference"/(p+".json"),dict(panel=p,order=key,input=h,outputs=hashes))
    print("end",idx,flush=True)


def seal(dest,orders,key,pilot,extras,manifest,study=STANDARD):
    rec=confirm(orders,pilot,key,study)
    splits=ar.get(manifest)
    assert splits["pilot"]==rec["pilot"]
    expected={p:splits["panels"][p]["extra"]for p in study.panels}
    assert expected=={p:ar.stamp(extras/(p+".npz"))for p in study.panels}
    items={}
    def add(slot,tick,name,p,h):
        path=file(dest,slot,tick,name,p,study)
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        assert a.shape==shape(p,study)and a.dtype==np.float32 and np.isfinite(a).all()
        label=path.relative_to(dest).as_posix()
        assert label not in items and ar.stamp(path)==h
        items[label]=h
    for i in range(8):
        await_fit(dest/f"lane{i}.log",i,timeout=18000)
        for tick in CLOCKS:
            for name in study.models:
                q=ar.get(dest/tick/str(i)/(name+".json"))
                assert (q["slot"],q["name"],q["clock"],q["order"])==(i,name,tick,key)
                assert q["reader"]==rec["runs"][i]["reader"][name]["file"]and q["input"]==expected
                for p in study.panels:add(i,tick,name,p,q["outputs"][p])
        print("validated",i,len(items),flush=True)
    for idx,p in enumerate(study.panels):
        await_fit(dest/f"linear{idx}.log",idx,timeout=18000)
        q=ar.get(dest/"reference"/(p+".json"))
        assert (q["order"],q["panel"],q["input"])==(key,p,expected[p])
        for name in LINEAR:add(0,"",name,p,q["outputs"][name])
    assert len(items)==len(study.panels)*(len(LINEAR)+16*len(study.models))
    ar.put(dest/"sealed.json",dict(locked=key,split=ar.stamp(manifest),files=items,
                                   sensors=NAMES,readers=study.readers,windows=study.windows))
    print("sealed",len(items),ar.stamp(dest/"sealed.json"),flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    t=sys.argv[2]
    if t=="seal":seal(dest,Path(sys.argv[3]),sys.argv[4],*map(Path,sys.argv[5:]))
    else:
        caller=linear if t=="reference"else run
        caller(dest,int(sys.argv[3]),Path(sys.argv[4]),sys.argv[5],*map(Path,sys.argv[6:]))
