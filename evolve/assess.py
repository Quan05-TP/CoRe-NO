"""Evaluate a frozen algorithm family against eight analytic and three neural controls."""
import argparse
from pathlib import Path
import json
import numpy as np
import time
from . import controls, panel, review, run, dispersion
from chronos import audit

BUDGETS=("time","steps")
PHYS=("Modes","ModeFast","ModeSlow","ModeReverse","Shrink","ShrinkReverse","Freeze","Uniform")
ALL=controls.ARMS+run.ARMS+PHYS
EXTERNAL=controls.ARMS+("FNO","UNet","ConvGRU")
PRIMARY=("Wave","Shrink","Modes")


def shrink(z,w):
    # Treat the two leads as common state and innovation. Conservative
    # updates when the trace mostly supports slowly evolving modes.
    rapid=w[:,:4].sum(1)[:,None,None]
    dc=z.mean(2,keepdims=True)
    spatial=z-dc
    state=dc+(.65+.35*rapid)*spatial
    center=state.mean(1,keepdims=True)
    return center+(.35+.65*rapid)*(state-center)


def physics(q):
    pred,meta=dispersion.variants(q)
    for name,idx in (("Shrink",[0,1,2,3,4]),("ShrinkReverse",[3,2,1,0,4])):
        s=time.perf_counter()
        z,w=dispersion.predict(q[:,idx])
        pred[name]=shrink(z,w)
        meta[name]=dict(seconds=time.perf_counter()-s,weights=w.mean(0).tolist())
    pred["Freeze"]=np.repeat(pred["Shrink"][:,:1],2,axis=1)
    meta["Freeze"]=meta["Shrink"].copy()
    s=time.perf_counter()
    matrices=dispersion._maps()[0]
    observations=q[:,:,panel.MASK].reshape(len(q),-1)
    pred["Uniform"]=(observations@matrices.mean(0)).reshape(len(q),2,100)
    meta["Uniform"]=dict(seconds=time.perf_counter()-s)
    return pred,meta


def analytic(public,root):
    code={k:panel.sha(Path(__file__).with_name(k+".py"))
          for k in ("assess","panel","controls","dispersion")}
    code["kernel"]=panel.sha(controls.kernel.__file__)
    for task in panel.TASKS:
        x,y,vx,vy,q,mu,sd,pins=panel.fetch(public,task)
        pred,meta=controls.predict(x,y,vx,vy,q,panel.MASK)
        physics_out,logs=physics(q)
        pred.update(physics_out)
        meta.update(logs)
        for arm,v in pred.items():
            for budget in BUDGETS:
                folder=root/budget
                for sub in ("pred","timing"):
                    (folder/sub).mkdir(parents=True,exist_ok=True)
                spec=dict(inputs=pins,code=code,budget=budget,deterministic=True)
                for seed in panel.SEEDS:
                    if not run.ready(folder,task,arm,seed,spec):
                        run.write(folder,task,arm,seed,v*sd+mu,dict(meta[arm],**spec))
        print("analytic",task,len(pred),flush=True)


def seal(raw,public,root):
    from tempfile import TemporaryDirectory
    # Independent re-export binds test row order and checks it contains only x.
    with TemporaryDirectory() as tmp:
        panel.export(raw,Path(tmp))
        if (Path(tmp)/"manifest.json").read_bytes()!=(public/"manifest.json").read_bytes():
            raise ValueError("inconsistent input order")
    pins={}
    for budget in BUDGETS:
        folder=root/budget
        for t in panel.TASKS:
            inputs=panel.fetch(public,t)[-1]
            for arm in ALL:
                for seed in panel.SEEDS:
                    spec=dict(inputs=inputs,budget=budget,task=t,arm=arm,seed=seed)
                    if not run.ready(folder,t,arm,seed,spec):
                        raise ValueError("missing "+str(spec))
                    row=json.loads((folder/"timing"/f"{t}.{arm}.{seed}.json").read_bytes())
                    if arm in run.ARMS:
                        if len(row["validation"])!=8 or row["batch"]!=64:
                            raise ValueError("budget")
                        if budget=="time" and not 0<row["seconds"]<=4.:
                            raise ValueError("time cap")
                        if budget=="steps" and row["steps"]!=512:
                            raise ValueError("wrong steps")
        pins[budget]=review.freeze(raw,folder,panel.TASKS,ALL)
    with TemporaryDirectory(dir=root) as tmp:
        audit._publish(root/"matrix.json",audit._encode(pins),Path(tmp))
    return panel.sha(root/"matrix.json")


def score(raw,public,root,digest):
    if digest!=seal(raw,public,root):
        raise ValueError("seal changed")
    pins=json.loads((root/"matrix.json").read_bytes())
    for b in BUDGETS:
        print("scoring",b,flush=True)
        review.review(raw,root/b,panel.TASKS,ALL,primary=PRIMARY,external=EXTERNAL,digest=pins[b])
    print("finished",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("analytic","seal","score"))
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
        p.error("missing path or digest")
