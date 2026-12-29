"""Pilot releases. No input path to optional blocks, full fields or targets."""
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from .aperture import GAPS,COMMON,N,design,NAMES
from .horizon_train import load_record,policy_seed,policies
from .horizon_readers import ALL
from .horizon_policy import decide,POLICY,ORDERS
from .horizon_data import PANELS,WINDOWS
from .aperture_linear import law,decide as posterior
from .aperture_fit import CLOCKS,SEEDS
from .evaluate import await_fit
from .budget import configure,clock
from .span_score import rows


def rule_names():
    return tuple(a+b for a in ("Spectral","Transport","Static","All","Low","High")
                 for b in ("Fraction","Energy"))


def get_pilot(folder,p,panels=PANELS,windows=WINDOWS):
    a=ar.get(folder/"pilot.json")
    data=ar.load(folder/(p+".npz"),a[p])
    assert set(data)=={"x"}
    x=data["x"]
    assert x.shape==(3,windows[panels.index(p)],COMMON+2)and np.isfinite(x).all()
    assert np.all(x[:,:,COMMON]==np.arange(3)[:,None])and (x[:,:,-1]>0.).all()
    return x


def run(folder,slot,pilot,fits,panels=PANELS,windows=WINDOWS,
        choose=decide,models_for=policies,actions=ORDERS,methods=POLICY):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(fits/f"lane{slot}.log",slot,timeout=24000)
    torch.cuda.set_per_process_memory_fraction(.30)
    data={p:torch.from_numpy(get_pilot(pilot,p,panels,windows)).cuda()for p in panels}
    for tick in CLOCKS:
        start=clock("cuda")
        models,prior=models_for(fits,slot,tick)
        files={}
        for p,x in data.items():
            g,n,d=x.shape
            idx,risk=choose(models,x.reshape(-1,d),prior)
            idx=idx.reshape(g,n,len(actions)).cpu().numpy().astype("u1")
            risk=risk.reshape(g,n,len(methods),N).cpu().numpy()
            assert idx.max()<N and (risk>=0).all()
            assert (idx[:,:,len(methods):len(methods)+N]==np.arange(N)).all()
            files[p]=ar.pack(folder/tick/str(slot)/(p+".npz"),choice=idx,risk=risk)
        print("decision",tick,slot,round(clock("cuda")-start,4),flush=True)
        ar.put(folder/tick/str(slot)/"orders.json",files)
    print("end",slot,flush=True)


def variance(folder,pilot,panels=PANELS,windows=WINDOWS):
    # The posterior depends on the pilot and a library calculated on the coordinates.
    first={p:get_pilot(pilot,p,panels,windows)for p in panels}
    result={p:[]for p in panels}
    for j,g in enumerate(GAPS):
        plans=design(g)
        base=law(plans[0,:COMMON])
        models=list(map(law,plans))
        for p,x in first.items():
            d=posterior(x[j,:,:COMMON],base,models)
            assert tuple(d)==rule_names()
            result[p].append(np.stack(list(d.values()),axis=-1))
    files={p:ar.pack(folder/"variance"/(p+".npz"),choice=np.stack(v).astype("u1"))
           for p,v in result.items()}
    ar.put(folder/"variance"/"orders.json",files)
    print("variance done",flush=True)


def costs(s,stage,tick,slot,trial,file):
    u,f=s["used"]["time"],s["used"]["fixed"]
    return dict(stage=stage,reader_tick=tick,slot=slot,seed=s["seed"],method=s["model"],
                params=s["parameters"],time_updates=u[0],time_seconds=u[1],fixed_updates=f[0],
                fixed_seconds=f[1],path_seconds=s["seconds"],trial_seconds=trial,
                batch=s["batch"],draw=s["draw"],weight_sha=file)


def verify(folder,base=False,panels=PANELS,windows=WINDOWS,orders=ORDERS,methods=POLICY):
    q=ar.get(folder/"orders.json")
    assert set(q)==set(panels)
    for p,n in zip(panels,windows):
        packet=ar.load(folder/(p+".npz"),q[p])
        k=packet["choice"]
        d=len(rule_names()if base else orders)
        assert k.dtype==np.uint8 and k.shape==(3,n,d)and k.max()<N
        if not base:
            r=packet["risk"]
            assert r.shape==(3,n,len(methods),N) and np.isfinite(r).all()and r.min()>=0
            assert (k[:,:,len(methods):-1]==np.arange(N)).all()
    return q


def lock(folder,pilot,home,fits,*,panels=PANELS,windows=WINDOWS,readers=ALL,seeds=SEEDS,
         actions=ORDERS,methods=POLICY,loader=load_record,seed_for=policy_seed,nrows=393216,
         path_for=lambda root,name,slot:root/"fit"/f"{name}_{slot}.json"):
    variance(folder,pilot,panels,windows)
    def check(f,base=False):return verify(f,base,panels,windows,actions,methods)
    meta=dict(orders=actions,policies=methods,variance=rule_names(),readers=readers,
              pilot=ar.stamp(pilot/"pilot.json"),rule=check(folder/"variance",True))
    cost=[]
    receipts=[]
    sources=set()
    trials=set()
    for slot,seed in enumerate(seeds):
        await_fit(folder/f"lane{slot}.log",slot,timeout=24000)
        records={}
        draws=set()
        plans=set()
        for name in readers:
            f=path_for(home,name,slot)
            m=loader(f,name,slot,seed,True)
            sources.add(m["source"])
            draws.add(m["stats"]["draw"])
            plans.add(m["actions"])
            records[name]=dict(meta=ar.stamp(f),file=m["file"])
            cost.append(costs(m["stats"],"reader","shared",slot,0.,m["file"]))
        assert len(draws)==len(plans)==1
        stages={}
        for tick in CLOCKS:
            q=fits/tick/str(slot)
            info=ar.get(q/"source.json")
            assert info["reader"]==records[readers[0]]["file"] and info["rows"]==nrows
            assert info["clock"]==tick and len(info["source_rule"])==3
            trials.add(info["source"])
            digests={}
            seed_draws=set()
            for name in methods:
                f=q/(name+".json")
                m=loader(f,name,slot,seed_for(slot),False)
                assert m["trial"]==info["trial"]
                digests[name]=dict(meta=ar.stamp(f),file=m["file"])
                seed_draws.add(m["stats"]["draw"])
                cost.append(costs(m["stats"],"choice",tick,slot,info["seconds"],m["file"]))
            assert len(seed_draws)==1
            stages[tick]=dict(policies=digests,source=info,files=check(folder/tick/str(slot)))
        receipts.append(dict(slot=slot,reader=records,actions=plans.pop(),stage=stages))
    assert len(sources)==len(trials)==1 and sources.isdisjoint(trials)
    assert len(cost)==8*(len(readers)+2*len(methods))
    rows(folder/"costs.csv",cost)
    ar.put(folder/"locked.json",dict(**meta,runs=receipts,source=sources.pop(),
                                    training=ar.stamp(folder/"costs.csv")))
    print("locked",ar.stamp(folder/"locked.json"),flush=True)


if __name__=="__main__":
    if sys.argv[2]=="lock":lock(Path(sys.argv[1]),*map(Path,sys.argv[3:]))
    else:run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
