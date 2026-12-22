"""Freeze every data-dependent artifact before releasing the isolated responses."""
import json
from pathlib import Path
import sys
import numpy as np
from observatory.inputs import FOLDS,TASKS,fold,sha
from . import train,model,prepare,infer
from observatory import inputs,modes,stats,calibrate,design
from pathway import train as objective
from chronos import neural
from candidate import physics
from ident import neural as layers

PINS={"selection.json":"db40be466cee3817f05631c606a30098101c37bc49d6d8c6135916604c27d5c4",
      "source/manifest.json":"fcae41b58adff477be1736e8ffa7e1956098e5e8263bb9c4f380b96e504db72d",
      "queries/manifest.json":"f114fc44af496161f493839b69fdec0dacedbe30621a498c37adf878139df7e2"}
LABELS="8f7598165c844af03a4935f340d23c3593ab246fb4e419c6e2b589cf673f0b9c"
CODE=("train.py","model.py","prepare.py","policy.py","moments.py","observe.py","infer.py","PROTOCOL.md","seal.py","score.py")
N={"Acoustic":64,"RB":64,"CFD":64,"Maze":64}


def check(root):
    pins={}
    def add(p):
        pins[p.relative_to(root).as_posix()]=sha(p)
        return pins[p.relative_to(root).as_posix()]
    for p,digest in PINS.items():
        if add(root/p)!=digest:
            raise ValueError(p)
    for k in ("source","queries"):
        for f,r in json.loads((root/k/"manifest.json").read_bytes()).items():
            if add(root/k/f)!=r["sha256"]:
                raise ValueError(f)
    for t in FOLDS:
        add(root/"cache"/(t+".npz"))
        for s in range(8):
            for arm in model.ARMS:
                rec=train.receipt(root,t,arm,s)
                if tuple(v[0] for v in rec["checks"][:7])!=train.STEPS:
                    raise ValueError("update schedule")
                for b,size in (("clock",10),("steps",7)):
                    step,_,val=min(rec["checks"][:size],key=lambda item:item[2])
                    if (step if val<rec["prior"] else 0)!=rec[b+"_step"]:
                        raise ValueError("invalid selection")
                for p in train.paths(root,t,arm,s):
                    add(p)
    keys={b+"."+a for a in model.ARMS for b in infer.BUDGETS}
    for t in TASKS:
        q=root/"query"/(t+".npz")
        add(q)
        obs=prepare.read(q)
        n=N[t]*len(prepare.ARMS)
        if obs["z"].shape!=(n,5,15) or any(obs[a].shape!=(n,2,100) for a in prepare.CPU):
            raise ValueError("query size")
        for s in range(8):
            p=root/"pred"/f"{t}.{s}.npz"
            j=p.with_suffix(".json")
            add(j)
            r=json.loads(j.read_bytes())
            if (add(p)!=r["pred"] or r["cache"]!=pins["cache/"+fold(t)+".npz"]
                    or r["query"]!=sha(q) or set(r["arms"])!=keys or r["task"]!=t or r["seed"]!=s):
                raise ValueError(p)
            out=prepare.read(p)
            if not np.array_equal(out["layout"],obs["layout"]):
                raise ValueError("layout")
            prior=obs["SpectralProbe"].astype("f8")*obs["sd"]+obs["mu"]
            for k in keys:
                b,a=k.split(".")
                pt,receipt=train.paths(root,fold(t),a,s)
                rec=json.loads(receipt.read_bytes())
                chosen=rec[b+"_step"]>0
                if r["arms"][k]["sha"]!=rec["sha"] or r["arms"][k]["selected"]!=chosen:
                    raise ValueError("checkpoint")
                raw=out[k+".Updated"]
                selected=raw if chosen else prior
                guarded=np.where((out["support"]<=1.)[:,None,None],selected,prior)
                if (raw.shape!=(n,2,100) or not np.isfinite(raw).all()
                        or not np.array_equal(selected,out[k+".Selected"])
                        or not np.array_equal(guarded,out[k+".Guard"])):
                    raise ValueError(("fallback",t,s,k))
            for b in infer.BUDGETS:
                for k in ("confidence","estimate","transport","analytic"):
                    a=out[b+"."+k]
                    if a.shape!=(n,16) or not np.isfinite(a).all():
                        raise ValueError("direction diagnostics")
                for k in ("NoTransport","NoAbstain","Positive"):
                    a=out[b+".gain."+k]
                    if a.shape!=(n,2,100) or not np.isfinite(a).all():
                        raise ValueError("ablation")
    if len(pins)!=564:
        raise ValueError(("inventory",len(pins)))
    dependencies=(inputs,modes,stats,calibrate,design,objective,neural,physics,layers,
                  inputs.cone,inputs.bank,inputs.physical,inputs.controls,model.previous.net,
                  model.previous,model.previous.operator_net,model.moments.old)
    return dict(files=pins,code={k:sha(Path(__file__).with_name(k)) for k in CODE},
                dependencies={m.__name__:sha(m.__file__) for m in dependencies})


def freeze(root):
    if (root/"labels").exists():
        raise ValueError("labels visible")
    obj=check(root)
    pin=root/"seal.json"
    if pin.exists() and obj!=json.loads(pin.read_bytes()):
        raise ValueError("changed results")
    if not pin.exists():
        with pin.open("x") as f:
            json.dump(obj,f,sort_keys=True,indent=2)
    return sha(pin)


def verify(root,digest):
    p=root/"seal.json"
    if sha(p)!=digest or check(root)!=json.loads(p.read_bytes()):
        raise ValueError("incorrect seal")


if __name__=="__main__":
    print(freeze(Path(sys.argv[1])))
