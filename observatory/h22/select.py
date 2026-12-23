"""A single nominee from development panels, simulations and two budgets."""
from pathlib import Path
import json,sys,platform
import numpy as np
import torch
from ..h21.select import dump,name,order,historical,gain
from ..h21 import exterior as E
from . import compare as B,supply,frozen

CANDIDATES=("Sector","FastRate","Balance","NoForce","BalanceRaw","DirectForce",
            "Registered","Hybrid")
MONITORS=("Full-pace-coherent","Arrival.Fixed","Flow.Free","Aligned.Joint")
SCREEN=CANDIDATES+MONITORS
check=B.check

def score(hist,sim):
    h=np.asarray(hist)
    if h.shape!=(6,)or not np.isfinite(h).all():raise ValueError("development")
    wave=h[:2].mean()
    thermal=h[4:].mean()
    pressure=h[2:4].mean()
    dense=100.*(1.-np.mean(sim[6:]))
    value=.3*(wave+thermal)+.2*min(wave,thermal)+.1*(pressure+dense)
    return dict(wave=wave,heat=thermal,pressure=pressure,simulation=dense,score=value)

def nominate(records):
    if not set(CANDIDATES).isdisjoint(MONITORS)or not set(SCREEN)<=set(B.NEURAL):
        raise ValueError("methods")
    if len(records)!=len(B.XSEEDS)*len(B.MODES)*len(SCREEN):raise ValueError("development count")
    res={}
    for arm in SCREEN:
        stages=[]
        for seed in B.XSEEDS:
            for mode in B.MODES:
                r=records[name(seed,mode,arm)]
                check(r,seed,mode,arm)
                for key,step in [("hist",r["chosen"]),("early",B.FIXED)]:
                    sim=next(x[3]for x in r["checks"]if x[0]==step)
                    stages.append(score(r[key],sim))
        res[arm]=dict(score=np.mean([v["score"]for v in stages]),values=stages)
    return dict(primary=max(CANDIDATES,key=lambda k:res[k]["score"]),
                eligible=list(CANDIDATES),development=res)

def execute(sim,root,pin):
    stock=root.parent/"pack"
    supply.check(sim,stock,pin)
    if E.digest(sim/"historical.npz")!=supply.B.HIST:raise ValueError("historical")
    root.mkdir(parents=True,exist_ok=True)
    inv=frozen.inspect(root,pin)
    folder=root/"dev"
    folder.mkdir(exist_ok=True)
    x,y,g=historical(sim)
    recs={}
    for i,k in enumerate(B.XSEEDS):
        for mode in B.MODES[::-1]if i else B.MODES:
            d=supply.data(sim,stock,mode)
            u=B.H.inputs(x,mode)
            for arm in order(k+(mode==B.MODES[0]),SCREEN):
                key=name(k,mode,arm)
                file=folder/(key+".json")
                if not file.exists():
                    m,best,fixed,r=B.train(arm,mode,d,k)
                    check(r,k,mode,arm)
                    r["hist"]=gain(B.forecast(m,u).cpu().numpy(),y,g)
                    m.load_state_dict(fixed)
                    r["early"]=gain(B.forecast(m,u).cpu().numpy(),y,g)
                    r["inventory"]=inv
                    del m,best,fixed
                    dump(file,r)
                    print(key,r["steps"],r["chosen"],np.round(r["hist"],3),flush=True)
                r=json.loads(file.read_bytes())
                if r["inventory"]!=inv:raise ValueError("different inventory")
                recs[key]=r
                check(r,k,mode,arm)
            del d,u
    doc=nominate(recs)
    doc.update(inventory=inv,stock=pin,seeds=list(B.XSEEDS),records=recs)
    doc["runtime"]=dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                        numpy=np.__version__,cuda=torch.version.cuda,platform=platform.system())
    frozen.verify(root,doc)
    f=root/"nomination.json"
    dump(f,doc)
    print(doc["primary"],E.digest(f),flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
