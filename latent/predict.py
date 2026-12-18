"""Evaluate locked candidates without opening the labeled holdout."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from evolve import panel, net, controls, run, assess
from phase import assess as phase
from . import bank, base, common, fit, state

BANK = {"Trace":"full","TraceOff":"no_trace","DriftOff":"no_direction","Unshrunk":"no_shrink"}
CPU = controls.ARMS+("Modes","Shrink","Spectrum","Transport")+tuple(BANK)
SECOND = common.CONTROLS+common.NAMES
ARMS = fit.ARMS+SECOND+CPU
REFERENCES = controls.ARMS+("Modes","Shrink","Spectrum","Transport")+net.ARMS+common.CONTROLS


def write(root,task,arm,seed,pred,v,meta):
    if v is not None:
        path = root/"var"/f"{task}.{arm}.{seed}.npz"
        if not path.exists():
            with path.open("xb") as f:
                np.savez(f,var=np.asarray(v,dtype="f8"))
        with np.load(path) as data:
            if not np.array_equal(data["var"],v):
                raise ValueError("conflicting variances")
        meta["variance_sha256"] = panel.sha(path)
    run.write(root,task,arm,seed,pred,meta)


def analytic(public,root):
    for task in panel.TASKS:
        x,y,vx,vy,q,mu,sd,pins = panel.fetch(public,task)
        pred,meta = controls.predict(x,y,vx,vy,q,panel.MASK)
        for f in (assess.physics,phase.candidates):
            est,logs = f(q)
            pred.update(est)
            meta.update(logs)
        variance = {}
        for arm,mode in BANK.items():
            start = time.perf_counter()
            pred[arm],variance[arm],aux = bank.predict(q,mode)
            meta[arm] = dict(seconds=time.perf_counter()-start,
                             entropy=float(aux["entropy"].mean()),
                             trace_rmse=float(aux["trace_rmse"].mean()),
                             code=panel.sha(bank.__file__))
        for arm in CPU:
            for seed in panel.SEEDS:
                if not run.ready(root,task,arm,seed,dict(inputs=pins,budget="cpu")):
                    row = dict(meta[arm],inputs=pins,budget="cpu",deterministic=True)
                    v = variance[arm]*sd**2 if arm in variance else None
                    write(root,task,arm,seed,pred[arm]*sd+mu,v,row)
        print("analytic",task,len(CPU),flush=True)


def verify_model(folder,task,arm,seed,pins):
    k = f"{task}.{arm}.{seed}"
    meta = json.loads((folder/(k+".json")).read_bytes())
    path = folder/(k+".pt")
    files = [fit.__file__,base.__file__,fit.clockfit.__file__,
             common.__file__ if arm in SECOND else net.__file__]
    if arm in common.NAMES+fit.EXTRA:
        files.append(state.__file__)
    expected = {Path(f).name:panel.sha(f) for f in files}
    if not (meta["code"]==expected and meta["sha256"]==panel.sha(path)
            and meta["inputs"]=={k:v for k,v in pins.items() if ".test." not in k}
            and (meta["task"],meta["arm"],meta["seed"])==(task,arm,seed)
            and meta["batch"]==64 and len(meta["checks"])==8 and meta["tf32"] is False
            and "A800" in meta["device"] and 0 < meta["seconds"] <= meta["cap_seconds"] == fit.CAP):
        raise ValueError("invalid model "+k)
    return path,meta


@torch.no_grad()
def neural(public,root,models,slot,stage):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if slot not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError("one GPU per slot")
    arms = fit.ARMS if stage=="first" else SECOND
    for task in panel.TASKS:
        *_,q,mu,sd,pins = panel.fetch(public,task)
        x = torch.as_tensor(q,device="cuda")
        for arm in arms:
            if run.ready(root,task,arm,slot,dict(inputs=pins,budget=stage)):
                continue
            path,m = verify_model(models,task,arm,slot,pins)
            build = fit.build if stage=="first" else common.build
            model = build(arm,panel.MASK)
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            model = model.cuda().eval()
            torch.cuda.synchronize()
            start = time.perf_counter()
            if arm in fit.EXTRA+common.NAMES:
                pred,var = model.estimate(x)
                v = var.cpu().numpy()*sd**2
            else:
                pred,v = model(x),None
            pred = pred.cpu().numpy()*sd+mu
            m.update(inputs=pins,budget=stage,query_wall=time.perf_counter()-start,
                     bank_sha256=panel.sha(bank.__file__))
            write(root,task,arm,slot,pred,v,m)
        print("queried",task,slot,stage,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("first","second","cpu"))
    for name in ("public","root","models"):
        p.add_argument(name,type=Path)
    p.add_argument("--slot",type=int)
    a = p.parse_args()
    for sub in ("pred","timing","var"):
        (a.root/sub).mkdir(exist_ok=True,parents=True)
    if a.stage=="cpu":
        analytic(a.public,a.root)
    else:
        neural(a.public,a.root,a.models,a.slot,a.stage)
