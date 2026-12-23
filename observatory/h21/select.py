"""Nominate one decoder before generating blinded forecasts."""
import json,sys,platform
from pathlib import Path
import numpy as np
import torch
from . import exterior as E,matches as B
from ..h20 import stream as S,pilots,dev

DEV_SEEDS=(183517,363481)
CANDIDATES=("Aligned.Joint","Aligned.Move","Aligned.Radius","Aligned.Signed",
            "Aligned.Plain","Full-pace-coherent","Shell.Move-pace-coherent","Signed-pace-coherent")
MONITORS=("First-pace-direct","Passage.Fixed","Flow.Free","Arrival.Fixed")
SCREEN=CANDIDATES+MONITORS

def dump(path,doc):
    b=(json.dumps(doc,sort_keys=True,allow_nan=False,indent=1)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=b:raise ValueError("different output "+str(path))
        return
    temp=path.with_suffix(path.suffix+".part")
    temp.write_bytes(b)
    temp.replace(path)

def name(k,mode,arm):
    return f"{k}_{mode}_{arm}"

def order(seed,arms):
    return np.random.default_rng(seed).permutation(list(arms)).tolist()

def historical(out):
    w,n=pilots.arrays(out,"historical")
    if list(n)!=[128,128,400,96,273,40]:raise ValueError(n)
    return w[:,:S.N],w[:,S.N:],np.cumsum(np.r_[0,n])

def gain(pred,truth,cuts):
    def score(w):
        cost=pilots.rms(w.astype("f8"))
        return np.array([cost[a:b].mean()for a,b in zip(cuts,cuts[1:])])
    return (100*(1.-score(pred-truth)/score(truth))).tolist()

def check(r,k,mode,arm,cap=B.CAP,fixed=B.FIXED):
    if (r["mode"],r["arm"],r["seed"],r["cap"],r["fixed_steps"],r["batch"])!=(
            mode,arm,k,cap,fixed,B.BATCH):
        raise ValueError((mode,arm,k))
    if not all(0.<t<=cap and np.isfinite(c) for s,t,c,v in r["checks"]):
        raise ValueError("cap")
    if r["chosen"]!=min(r["checks"],key=lambda x:x[2])[0]:raise ValueError("chosen")
    if fixed not in [z[0]for z in r["checks"]]:raise ValueError("early")

def nominate(records):
    result={}
    if len(records)!=len(DEV_SEEDS)*len(B.MODES)*len(SCREEN):raise ValueError("missing fits")
    for arm in SCREEN:
        rows=[]
        for seed in DEV_SEEDS:
            stages=[]
            for mode in B.MODES:
                v=records[name(seed,mode,arm)]
                check(v,seed,mode,arm)
                p=v["hist"]
                wave=np.mean(p[:2])
                heat=np.mean(p[4:])
                stress=np.mean(p[2:4])
                g=100*(1.-np.asarray(min(v["checks"],key=lambda q:q[2])[3]))
                sim=np.mean(g[6:])
                # One global nomination without population-specific routing.
                score=.60*(wave+heat)/2+.20*min(wave,heat)+.10*stress+.10*sim
                stages.append(dict(wave=wave,heat=heat,pressure=stress,sim=sim,score=score))
            rows.append(stages)
        score=np.mean([v["score"]for z in rows for v in z])
        result[arm]=dict(score=score,values=rows)
    k=max(CANDIDATES,key=lambda arm:result[arm]["score"])
    return dict(primary=k,eligible=list(CANDIDATES),development=result)

def execute(out,root):
    E.check(out)
    if E.digest(out/"historical.npz")!="1a15975c2100c52b50de139a8e5eb8130b27adf5d6ecf2f6a28eeee5d14a73fc":
        raise ValueError("development input")
    root.mkdir(exist_ok=True,parents=True)
    folder=root/"dev"
    folder.mkdir(exist_ok=True)
    x,y,g=historical(out)
    recs={}
    for i,k in enumerate(DEV_SEEDS):
        for mode in B.MODES[::-1]if i else B.MODES:
            d=B.data(out,mode)
            u=B.inputs(x,mode)
            for arm in order(k+(mode==B.MODES[0]),SCREEN):
                key=name(k,mode,arm)
                f=folder/(key+".json")
                if not f.exists():
                    m,best,fixed,r=B.train(arm,mode,d,k)
                    check(r,k,mode,arm)
                    r["hist"]=gain(B.forecast(m,u).cpu().numpy(),y,g)
                    m.load_state_dict(fixed)
                    r["early"]=gain(B.forecast(m,u).cpu().numpy(),y,g)
                    del m,best,fixed
                    dump(f,r)
                    print(key,r["steps"],r["chosen"],*np.round(r["hist"],3),flush=True)
                recs[key]=json.loads(f.read_bytes())
                check(recs[key],k,mode,arm)
            del d,u
    doc=nominate(recs)
    doc["seeds"]=list(DEV_SEEDS)
    doc["records"]=recs
    doc["runtime"]=dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                        numpy=np.__version__,cuda=torch.version.cuda,platform=platform.system())
    f=root/"nomination.json"
    dump(f,doc)
    print(doc["primary"],E.digest(f),flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        execute(*map(Path,sys.argv[1:]))
