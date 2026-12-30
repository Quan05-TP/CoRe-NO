"""Common archive-only support and prior decisions. No test targets here."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from reach53.horizon_forecast import kernels,traces
from reach53.budget import configure
from . import book70 as b,orderbook69 as order
from . import orders69 as prior,forecast69 as fore
from .probe67 import Projection
from .book70 import past as h,replay,ar,SUPPORT,EXTRA_PLANS,COUNTS,STEPS,design,name

CPU=("AKR","Trace")


def cpupath(home,p,g):return home/SUPPORT/(name(p,g)+".npz")


def check(home,p,g):
    f=cpupath(home,p,g)
    doc=ar.get(f.with_suffix(".json"))
    assert doc["inputs"]==b.inventory()and doc["tag"]==name(p,g)
    return ar.load(f,doc["sha"])


def prepare(home,slot):
    assert slot in b.SLOTS and len(EXTRA_PLANS)==8
    p,g=EXTRA_PLANS[slot]
    f=cpupath(home,p,g)
    if not f.with_suffix(".json").exists():
        start=time.monotonic()
        inv=b.identities(home)
        raw=b.arrays(home,inv,p,g,"history")
        _,ix,_=b.source_book("Cavity",g)
        z=raw[:,ix].reshape(-1,6,75)
        pieces={k:[]for k in CPU}
        for a,plan in enumerate(design(g)):
            v,scale=replay.units(z[:,a])
            for k,fn in zip(CPU,(kernels,traces)):
                out=fn(v.astype("d"),plan)[k].astype("f")*scale
                pieces[k].append(out.reshape(-1,32,16))
            print("complete",slot,name(p,g),a,flush=True)
        sha=b.save(f,**{k:np.stack(v,2)for k,v in pieces.items()})
        ar.put(f.with_suffix(".json"),dict(tag=name(p,g),inputs=b.inventory(),sha=sha,
                 n=len(raw),seconds=time.monotonic()-start))
    q=check(home,p,g)
    assert tuple(q)==CPU and all(v.shape==(COUNTS[p]//STEPS[p],32,6,16)for v in q.values())
    print("end",slot,flush=True)


def initialize(home,slot,tick,device,include_old=True):
    nets={k:b.ask.get(home,slot,tick,k,device)[0]for k in b.policy.STRATEGIES}
    priors=ar.get(b.ask.folder(home,slot,tick)/"source.json")["prior"]
    base=b.bank.get(home,slot,b.meta.BASE,tick,device)[0]
    core=dict(nets=nets,base=base,pricing=priors)
    if not include_old:return core
    new={k:h.design.get(home,slot,tick,k,device)[0]for k in h.policy.STRATEGIES}
    previous=ar.get(h.design.folder(home,slot,tick)/"source.json")["prior"]
    legacy=h.inherited.learn68.restore_all(home,slot,tick,device)
    prop=replay.old_model(home,slot,h.inherited.PRIMARY,tick,device)
    return dict(**core,new=new,previous=previous,legacy=legacy,prop=prop)


def raw(net,g,x):
    if callable(getattr(net,"geometry",None)):net.geometry(g,None)
    return torch.stack([forecast(net,g,a,x[:,:,a])for a in range(6)],2)


def forecast(net,g,a,x):
    z,u=replay.packet(x,g,a)
    v=net
    value=torch.cat([v(part)for part in z.flatten(0,1).contiguous().split(fore.BATCH)])
    return value.reshape(*u.shape[:-1],16).double()*u.double()


@torch.no_grad()
def past_choices(pack,g,x,y,pil,state):
    device=pil.device
    n,t=pil.shape[:2]
    current=order.choices(pack["new"],g,x,y,pil,pack["previous"][str(g)])["choice"]
    models,prior_rule=pack["legacy"]
    for v in models.values():
        if callable(getattr(v,"geometry",None)):v.geometry(g,None)
    z=replay.units(pil.flatten(0,1).cpu().numpy())[0]
    u=torch.tensor(prior.initial(z,g),device=device)
    picked,audit,_=prior.choose(models,prior_rule,u)
    analytic,_=prior.analytic(z,g,state,device)
    calc=Projection().double().cpu()
    calc.geometry(g,None)
    more=torch.cat([calc(j)[:,:,:3]for j in u.cpu().double().split(256)])
    extra=more.argmax(1).numpy()
    anchor=raw(pack["prop"],g,x)
    proxy=[]
    for i in range(0,n,32):
        sl=slice(i,i+32)
        proposal=torch.tensor(audit[:,:6],device=device,dtype=torch.double).reshape(n,t,6)
        proxy.append(h.ext.decide(x[sl].double(),y[sl].double(),anchor[sl],
             pil[sl].double(),design(g),proposal[sl])[0])
    history=torch.cat(proxy).flatten(0,1).cpu().numpy()
    arr=np.column_stack((current,history,picked,analytic,extra))
    assert arr.shape==(n*t,len(h.ACTIONS))and np.array_equal(arr.astype("u1"),arr)and arr.max()<6
    return arr.astype("u1")


if __name__=="__main__":
    job,i,loc=sys.argv[1:]
    assert job==SUPPORT
    configure()
    prepare(Path(loc),int(i))
