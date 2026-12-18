"""Deterministic controls, full audit, freezing and scoring for chronos."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import ambiguity, audit, kernel, panel, report, transport, verify

TASKS = panel.FAMILIES+("RBv",)
SEEDS = tuple(range(8))
NETWORKS = ("FNO","UNet","ConvGRU","MLP")
EXTERNAL = NETWORKS+kernel.ARMS+("Mean","Harmonic","Matern")
METHODS = ("Replay","Global","Pooled","NoPrior","Transfer")
ARMS = EXTERNAL+METHODS
PRIMARY = "Transfer"


def _pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(folder,name,bits):
    folder.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        audit._publish(folder/name,bits,Path(tmp))


def analytic(public,root):
    manifest = json.loads((public/"manifest.json").read_bytes())
    code = {k:_pin(Path(v)) for k,v in dict(panel=panel.__file__,kernel=kernel.__file__,
                                            transport=transport.__file__,driver=__file__).items()}
    for layout in panel.LAYOUTS:
        folder = root/layout
        for task in TASKS:
            print("fitting",layout,task,flush=True)
            skip = task!="RBv"
            sources = [t for t in panel.FAMILIES if t!=task] if skip else [task]
            names = [f"{t}.{s}.npz" for t in sources for s in ("train","val")]+[task+".test.npz"]
            pins = {k:_pin(public/k) for k in names}
            if any(pins[k]!=manifest[k][1] for k in pins):
                raise ValueError("changed export")
            x,y = panel.fetch(public,task,layout,"train")
            vx,vy = panel.fetch(public,task,layout,"val")
            q,mean,scale = panel.fetch(public,task,layout,"test")
            pred,meta = transport.predict(layout,x,y,vx,vy,q,skip)
            baselines,logs = kernel.predict(layout,x,y,vx,vy,q,skip)
            pred.update(baselines)
            meta.update(logs)
            # Additional falsification tests have the same 38-law bank.
            # They live outside the primary matrix to avoid duplicate controls.
            if layout=="three":
                for method,order in (("Swap",[1,0,2]),("Repeat",[2,2,2])):
                    def change(u):
                        z = u[:,order].copy()
                        vals = z.reshape(len(z),3,400)[:,:,panel.indices(layout)]
                        return z/np.maximum((vals**2).mean((1,2))**.5,1.e-8)[:,None,None,None]
                    def rescale(u):
                        vals = u[:,order].reshape(len(u),3,400)[:,:,panel.indices(layout)]
                        return np.maximum((vals**2).mean((1,2))**.5,1.e-8)[:,None]
                    a,b,c = (rescale(u) if skip else 1. for u in (x,vx,q))
                    p,m = transport.predict(layout,change(x),y/a,change(vx),vy/b,change(q),skip)
                    pred[method],meta[method] = c*p[PRIMARY],m[PRIMARY]
            for arm,v in pred.items():
                rec = meta[arm]
                raw = (v*scale+mean).astype("f4")
                if not np.isfinite(raw).all() or raw.shape!=(len(q),100):
                    raise ValueError(arm)
                buf = BytesIO()
                np.savez(buf,pred=raw)
                bits = buf.getvalue()
                dest = folder if arm in ARMS else root/"order"
                for seed in SEEDS:
                    key = f"{task}.{arm}.{seed}"
                    stamp = dict(rec,seed=seed,task=task,arm=arm,layout=layout,code=code,
                                 deterministic=True,inputs=pins,
                                 prediction_sha256=hashlib.sha256(bits).hexdigest())
                    _save(dest/"pred",key+".npz",bits)
                    path = dest/"timing"/(key+".json")
                    if path.exists():
                        old = json.loads(path.read_bytes())
                        for attr in ("seconds","inference"):
                            if attr in old:
                                stamp[attr] = old[attr]
                    _save(dest/"timing",key+".json",audit._encode(stamp))
            if layout=="three":
                for seed in SEEDS:
                    key = f"{task}.Transfer.{seed}.npz"
                    _save(root/"order"/"pred",key,(folder/"pred"/key).read_bytes())


def seal(raw,public,root):
    check = verify.verify(raw,public,root,TASKS,ARMS,SEEDS)
    print("verified",check,flush=True)
    digests = {}
    for task in TASKS:
        for seed in SEEDS:
            file = f"{task}.Transfer.{seed}.npz"
            if _pin(root/"order"/"pred"/file)!=_pin(root/"three"/"pred"/file):
                raise ValueError("changed matched reference")
            for arm in ("Repeat","Swap"):
                key = f"{task}.{arm}.{seed}"
                rec = json.loads((root/"order"/"timing"/(key+".json")).read_bytes())
                if (rec["prediction_sha256"]!=_pin(root/"order"/"pred"/(key+".npz")) or
                    rec["inputs"]!=json.loads((root/f"neural.{task}.inputs.json").read_bytes())):
                    raise ValueError("bad intervention receipt")
    for layout,arms in suites():
        digests[layout] = audit.freeze(raw,root/layout,TASKS,arms,SEEDS)
    _save(root,"digests.json",audit._encode(digests))
    return _pin(root/"digests.json")


def suites():
    return [(l,ARMS) for l in panel.LAYOUTS]+[("order",("Swap","Repeat",PRIMARY))]


def score(raw,public,root,digest,draws=10000):
    if digest!=seal(raw,public,root):
        raise ValueError("seal changed")
    pins = json.loads((root/"digests.json").read_bytes())
    for l,arms in suites():
        audit.score(raw,root/l,TASKS,arms,SEEDS,pins[l])
        controls = EXTERNAL if l!="order" else ("Swap","Repeat")
        print("scored",l,flush=True)
        if not (root/l/"report").exists():
            report.report(root/l,PRIMARY,controls,draws)
    for l in ("one","small"):
        dest = root/"three"/"report"/("paired_"+l+".csv")
        if not dest.exists():
            report.compare(root/l,root/"three",PRIMARY,draws)
    if not (root/"ambiguity").exists():
        ambiguity.run(raw,root/"ambiguity",TASKS)
    print("completed",root,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=["analytic","seal","score"])
    p.add_argument("public",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--raw",type=Path)
    p.add_argument("--digest")
    args = p.parse_args()
    if args.step=="analytic":
        analytic(args.public,args.root)
    elif args.step=="seal" and args.raw:
        print(seal(args.raw,args.public,args.root))
    elif args.step=="score" and args.raw and args.digest:
        score(args.raw,args.public,args.root,args.digest)
    else:
        p.error("missing --raw or --digest")
