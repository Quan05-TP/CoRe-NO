"""Match each paired H53 anchor and strong baseline on the same synthetic fields."""
from pathlib import Path
import torch,sys,time
from reach53 import archive as ar
from reach53.frontier_train import restore
from reach53.budget import configure,fit,digest,purge
from reach53.schedule import snapshot
from . import match68,fit as bank,fields70 as sim
from .replay69 import units
from reach53.aperture import GAPS
import numpy as np

MODELS=("MeanShell","SelfScale","Gradient","ScoreField","NoCalibration","Recenter","MaskedFNO","Senseiver")
FOLDER="mechanics70a"


def numeric(home,slot):
    """Exactly 393,216 source examples and one paid action per example.

    Each seed uses all simulation cohorts, but a separate fixed sub-sampling
    and action stream. Keep the entire 40-trajectory range eligible. Derive
    the scale from the purchased packet alone, even for quiet sensors.
    """
    parts=[]
    sources=[]
    for j in range(8):
        for k in range(len(sim.KINDS)):
            for b in range(sim.BANDS):
                f=sim.path(home,"fit",j,k,b)
                d=ar.get(f.with_suffix(".json"))
                assert d["seed"]==sim.seed("fit",j,k,b) and d["n"]==sim.N
                raw=ar.load(f.with_suffix(".npz"),d["sha"])
                for g in sim.GAPS:
                    n=sim.N*sim.COPIES
                    rng=np.random.default_rng(d["seed"]+120000000*slot+g*2000000003)
                    rows=rng.permutation(n)[:2048]
                    a=rng.permutation(np.arange(2048)%6)
                    order=sim.locations(g)[2]
                    q=raw["q"+str(g)][rows]
                    assert q.shape[1]==order.max()+1
                    rawobs=q[np.arange(len(rows))[:,None],order[a]]
                    unit,scale=units(rawobs)
                    z=np.empty((len(rows),93),"f")
                    z[:,:75]=unit
                    z[:,75]=a+GAPS.index(g)*6
                    z[:,76]=1.
                    z[:,77:]=raw["y"+str(g)][rows]/scale
                    assert np.isfinite(z).all()
                    parts.append(torch.from_numpy(z))
                    sources.append((j,k,b,g,d["sha"]))
    z=torch.cat(parts,0)
    assert z.shape==(393216,93)
    return z.cuda(),sources


def trainset(home,slot):
    start=time.monotonic()
    z,sources=numeric(home,slot)
    assert torch.isfinite(z).all()
    key=digest(z)
    acts=digest(z[:,75].contiguous())
    file=home/FOLDER/(str(slot)+"_source.json")
    doc=dict(slot=slot,key=key,action=acts,shape=list(z.shape),sources=list(map(list,sources)))
    if not file.exists():ar.put(file,dict(doc,load_seconds=time.monotonic()-start))
    d=ar.get(file)
    assert all(d[k]==v for k,v in doc.items())
    return z,key,acts


def verify(home,slot,k):
    assert k in MODELS
    doc,file=bank.check(home/FOLDER,slot,k)
    q=ar.get(home/FOLDER/(str(slot)+"_source.json"))
    assert doc["source"]==q["key"] and doc["actions"]==q["action"]
    return doc,file


def get(home,slot,name,tick,device="cuda"):
    doc,p=verify(home,slot,name)
    return restore(match68.factory(name),p,tick,device),doc


def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1 and slot in range(8)
    assert "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.76)
    folder=home/FOLDER/"fit"
    folder.mkdir(exist_ok=True,parents=True)
    z,key,act=trainset(home,slot)
    seed=bank.SEEDS[slot]
    print("source",slot,key,act,len(z),flush=True)
    opts=dict(factory=match68.factory,loss_fn=bank.objective,lr=bank.LR,batch=128)
    fit(MODELS[0],z,691021,limit=5.,steps=128,**opts)
    draws=set()
    for name in ("MeanShell",*bank.sequence(MODELS[1:],slot)):
        purge()
        f=folder/f"{name}_{slot}.json"
        if not f.exists():
            print("start",name,slot,time.time(),flush=True)
            model,stats,weights=fit(name,z,seed,limit=bank.SECONDS,steps=bank.STEPS,**opts)
            ar.put(f,dict(source=key,actions=act,stats=stats,file=snapshot(f.with_suffix(".pt"),weights)))
            del model,weights
        rec,_=verify(home,slot,name)
        draws.add(rec["stats"]["draw"])
        assert len(draws)==1
        print("complete",slot,name,rec["stats"]["used"],flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==FOLDER
    run(Path(home),int(i))
