"""Check training receipts and hash both protocols before opening targets."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from chronos import audit
from evolve import panel, run, controls, assess as previous, review
from . import propagate, spectrum, worker

BUDGETS=("time","steps")
OTHER=("Spectrum","Transport","NoAxis","FullChange","Backwards","Stationary")
ALL=worker.ARMS+worker.EXTRAS+previous.PHYS+controls.ARMS+OTHER
EXTERNAL=controls.ARMS+("Wave","Set","FNO","UNet","ConvGRU","Shrink","Modes")
PRIMARY=("Phase","Spectrum")


def candidates(q):
    rows,meta={},{}
    for arm,fn in (
            ("Spectrum",propagate.predict),("Transport",spectrum.predict),
            ("NoAxis",lambda z:propagate.predict(z,axis=False)),
            ("FullChange",lambda z:propagate.predict(z,raw=True)),
            ("Backwards",lambda z:propagate.predict(z[:,[3,2,1,0,4]]))):
        s=time.perf_counter()
        pred,w=fn(q)
        rows[arm]=pred
        meta[arm]=dict(seconds=time.perf_counter()-s,weights=w.mean(0).tolist())
    rows["Stationary"]=np.repeat(rows["Spectrum"][:,:1],2,axis=1)
    meta["Stationary"]=meta["Spectrum"]
    return rows,meta


def analytic(public,root):
    previous.analytic(public,root)
    code={m.__name__:panel.sha(m.__file__) for m in (propagate,spectrum,previous.dispersion,panel)}
    code["driver"]=panel.sha(__file__)
    for t in panel.TASKS:
        *_,q,mu,sd,inputs=panel.fetch(public,t)
        pred,info=candidates(q)
        for b in BUDGETS:
            for arm in OTHER:
                for i in panel.SEEDS:
                    row=dict(inputs=inputs,code=code,budget=b,deterministic=True)
                    if not run.ready(root/b,t,arm,i,row):
                        run.write(root/b,t,arm,i,pred[arm]*sd+mu,dict(row,**info[arm]))
        print(t,"complete",flush=True)


def seal(raw,public,root):
    with TemporaryDirectory() as temp:
        panel.export(raw,Path(temp))
        if (Path(temp)/"manifest.json").read_bytes()!=(public/"manifest.json").read_bytes():
            raise ValueError("unexpected input archive")
    pins={}
    for b in BUDGETS:
        for t in panel.TASKS:
            inputs=panel.fetch(public,t)[-1]
            for arm in ALL:
                for seed in panel.SEEDS:
                    spec=dict(inputs=inputs,budget=b,task=t,arm=arm,seed=seed)
                    if not run.ready(root/b,t,arm,seed,spec):
                        raise ValueError("missing receipt "+str(spec))
                    row=json.loads((root/b/"timing"/f"{t}.{arm}.{seed}.json").read_bytes())
                    if arm in worker.ARMS+worker.EXTRAS:
                        if (len(row["validation"])!=8 or row["batch"]!=64 or
                                "A800" not in row["device"] or
                                row["code"]["worker"]!=panel.sha(worker.__file__) or
                                row["code"]["phase.neural"]!=panel.sha(worker.neural.__file__)):
                            raise ValueError("mismatched model configuration")
                        if b=="time" and not 0<row["seconds"]<=worker.CAP:
                            raise ValueError("device training time")
                        if b=="steps" and row["steps"]!=worker.STEPS:
                            raise ValueError("step cap")
        pins[b]=review.freeze(raw,root/b,panel.TASKS,ALL)
    with TemporaryDirectory(dir=root) as tmp:
        audit._publish(root/"matrix.json",audit._encode(pins),Path(tmp))
    return panel.sha(root/"matrix.json")


def score(raw,public,root,digest):
    if seal(raw,public,root)!=digest:
        raise ValueError("sealed matrix changed")
    pins=json.loads((root/"matrix.json").read_bytes())
    for b in BUDGETS:
        review.review(raw,root/b,panel.TASKS,ALL,primary=PRIMARY,external=EXTERNAL,digest=pins[b])
        print("scored",b,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["analytic","seal","score"])
    p.add_argument("public",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--raw",type=Path)
    p.add_argument("--digest")
    a=p.parse_args()
    if a.stage=="analytic":
        analytic(a.public,a.root)
    elif a.stage=="seal" and a.raw:
        print(seal(a.raw,a.public,a.root))
    elif a.stage=="score" and a.raw and a.digest:
        score(a.raw,a.public,a.root,a.digest)
    else:
        p.error("missing raw or digest")
