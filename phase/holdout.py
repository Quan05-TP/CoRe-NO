"""Confirmation on H2 with weights fixed before the new queries were available."""
import argparse
import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import numpy as np
import torch

from chronos import audit,report
from evolve import controls,panel,run,review,assess as old
from . import worker,assess,prior


ARMS=worker.ARMS+controls.ARMS+old.PHYS+assess.OTHER
REF=controls.ARMS+("Wave","Set","FNO","UNet","ConvGRU","Shrink","Modes")


def query(public,root,models,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for name in ("timing","pred"):
        (root/name).mkdir(exist_ok=True,parents=True)
    for task in panel.TASKS:
        *_,q,mu,sd,pins=panel.fetch(public,task)
        for arm in worker.ARMS:
            key=f"{task}.{arm}.{slot}"
            path=models/(key+".pt")
            m=json.loads((models/(key+".json")).read_bytes())
            if (m["sha256"]!=panel.sha(path) or m["seed"]!=slot or m["arm"]!=arm
                or m["inputs"]!={k:v for k,v in pins.items() if ".test." not in k}
                or not 0<m["seconds"]<=8. or m["batch"]!=64 or len(m["validation"])!=8):
                raise ValueError("invalid fitted model "+key)
            model=prior.build(arm,panel.MASK)
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            model=model.cuda().eval()
            with torch.no_grad():
                pred=model(torch.as_tensor(q,device="cuda")).cpu().numpy()*sd+mu
            m.update(inputs=pins,budget="shared",prior=panel.sha(prior.__file__))
            run.write(root,task,arm,slot,pred,m)
            print("done",key,flush=True)


def analytic(public,root):
    for name in ("timing","pred"):
        (root/name).mkdir(exist_ok=True,parents=True)
    for task in panel.TASKS:
        x,y,vx,vy,q,mu,sd,pins=panel.fetch(public,task)
        pred,meta=controls.predict(x,y,vx,vy,q,panel.MASK)
        for f in (old.physics,assess.candidates):
            estimates,logs=f(q)
            pred.update(estimates)
            meta.update(logs)
        for arm,v in pred.items():
            m=dict(meta[arm],inputs=pins,budget="shared",deterministic=True)
            for i in panel.SEEDS:
                if not run.ready(root,task,arm,i,dict(inputs=pins,budget="shared")):
                    run.write(root,task,arm,i,v*sd+mu,m)
        print(task,flush=True)


def seal(raw,public,root):
    with TemporaryDirectory() as tmp:
        panel.export(raw,Path(tmp))
        if panel.sha(Path(tmp)/"manifest.json")!=panel.sha(public/"manifest.json"):
            raise ValueError("row order")
    for task in panel.TASKS:
        pins=panel.fetch(public,task)[-1]
        for arm in ARMS:
            for i in panel.SEEDS:
                if not run.ready(root,task,arm,i,dict(inputs=pins,budget="shared",task=task,arm=arm,seed=i)):
                    raise ValueError("missing receipt")
    return review.freeze(raw,root,panel.TASKS,ARMS)


def score(raw,public,root,digest):
    if digest!=seal(raw,public,root):
        raise ValueError("seal changed")
    review.review(raw,root,panel.TASKS,ARMS,primary=("Phase","Spectrum"),external=REF,digest=digest)
    s,receipt,g,v=review._score(raw,root,panel.TASKS,ARMS,panel.SEEDS,digest)
    choices={"Phase":{"neural":[a for a in worker.ARMS if a!="Phase"],
                      "standard":["FNO","ConvGRU","UNet"],"bag":["Bag"]}}
    a=review._rows(s,g,v,choices,10000)["Phase"]
    if not (root/"neural.csv").exists():
        report._csv(root/"neural.csv",a)
    rows=[]
    for task in panel.TASKS:
        with np.load(raw/(task+".test.npz"),allow_pickle=False) as z:
            truth=np.diff(z["y"].astype(float),axis=1)
        for arm in ARMS:
            ds=[]
            for i in panel.SEEDS:
                with np.load(root/"pred"/f"{task}.{arm}.{i}.npz") as p:
                    ds.append(np.diff(p["pred"].astype(float),axis=1))
            change=np.stack(ds)
            rms=np.sqrt((change**2).mean())
            norm=np.sqrt((truth**2).mean())
            rows.append(dict(task=task,arm=arm,relative_rms=rms/norm,
                             cosine=(change*truth).mean()/(rms*norm) if rms else None,
                             relative_mse=((change-truth)**2).mean()/norm**2))
    if not (root/"motion.csv").exists():
        report._csv(root/"motion.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("query","analytic","seal","score"))
    for name in ("raw","public","root","models"):
        p.add_argument(name,type=Path)
    p.add_argument("--slot",type=int)
    p.add_argument("--digest")
    a=p.parse_args()
    if a.stage=="query":
        query(a.public,a.root,a.models,a.slot)
    elif a.stage=="analytic":
        analytic(a.public,a.root)
    elif a.stage=="seal":
        print(seal(a.raw,a.public,a.root))
    else:
        score(a.raw,a.public,a.root,a.digest)
