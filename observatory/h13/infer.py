"""One readout for each policy, on the identical measured scalar bundle."""
import sys,json,time
from pathlib import Path
import numpy as np
import torch
from observatory.inputs import sha,save
from . import model,prepare,train,menu,calibration

BUDGETS=("clock","steps")
VERSIONS=("Raw","Cal")


@torch.no_grad()
def infer(root,t,slot):
    path=root/"query"/(t+".npz")
    q=prepare.read(path)
    n=int(q["cal_n"])
    m=n+prepare.N["test"]
    if len(q["ids"])!=len(menu.POLICIES)*m:
        raise ValueError(t)
    inputs=[torch.tensor(q[k],device="cuda") for k in ("z","ids","feat")]
    preds,receipt={},{}
    for arm in model.ARMS:
        r=train.receipt(root,t,arm,slot)
        weights=torch.load(train.paths(root,t,arm,slot)[0],map_location="cpu",weights_only=True)
        net=model.Reader(arm).cuda().eval()
        for b in BUDGETS:
            name=b+"."+arm
            net.load_state_dict(weights[b])
            net(*inputs)
            torch.cuda.synchronize()
            start=time.monotonic()
            out=net(*inputs)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            p=out.cpu().numpy().astype(float)*q["sd"]
            raw,adjusted,desc=[],[],[]
            for j in range(len(menu.POLICIES)):
                take=slice(j*m,(j+1)*m)
                raw.append(p[take][n:])
                calibrated,d=calibration.calibrate(p[take],q["feat"][take],q["sd"][take],q["cal_y"])
                adjusted.append(calibrated)
                desc.append(d)
            preds[name+".Raw"]=np.stack(raw)
            preds[name+".Cal"]=np.stack(adjusted)
            if arm=="Direct":
                for k in desc[0]:
                    preds[b+".diag."+k]=np.stack([a[k] for a in desc])
            receipt[name]=dict(sha=r["sha"],seconds=elapsed,step=r[b+"_step"])
    for a in preds.values():
        if a.shape!=(len(menu.POLICIES),prepare.N["test"],16) or not np.isfinite(a).all():
            raise ValueError("output")
    p=root/"pred"/f"{t}.{slot}.npz"
    save(p,**preds)
    record=dict(sha=sha(p),query=sha(path),task=t,slot=slot,results=receipt)
    p.with_suffix(".json").write_text(json.dumps(record,allow_nan=False))
    print("predicted",t,slot,flush=True)


def run(root,slot,selected=None):
    train.setup(slot)
    if (root/"labels").exists() or (root/"seal.json").exists():
        raise ValueError("already labeled")
    for t in prepare.TASKS:
        if selected is not None and t!=selected:
            continue
        infer(root,t,slot)
    print("INFER COMPLETE",slot,selected or "all",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
