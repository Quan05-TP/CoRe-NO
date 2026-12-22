"""Re-evaluate every predictor on exactly the same realized observations."""
import sys,json,time
from pathlib import Path
import numpy as np
import torch
from observatory.inputs import sha,save
from observatory.h13 import calibration
from . import model,prepare,train,menu,decision

BUDGETS=decision.BUDGETS
VERSIONS=("Raw","Cal")

def variants(arm):
    return VERSIONS+(("Gate",) if arm in model.ARMS[:3] else ())

def query(root,t,b):
    return root/"query"/(t+"."+b+".npz")

@torch.no_grad()
def infer(root,t,slot):
    preds,receipt,digests={},{},{}
    for b in BUDGETS:
        path=query(root,t,b)
        digests[b]=sha(path)
        q=prepare.read(path)
        n=int(q["cal_n"])
        m=n+prepare.TEST[t]
        if len(q["ids"])!=len(menu.POLICIES)*m:
            raise ValueError(t)
        inputs=[torch.tensor(q[k],device="cuda") for k in ("z","ids","feat")]
        for arm in model.ARMS:
            r=train.receipt(root,t,arm,slot)
            weights=torch.load(train.paths(root,t,arm,slot)[0],map_location="cpu",weights_only=True)
            net=model.Reader(arm).cuda().eval()
            name=b+"."+arm
            net.load_state_dict(weights[b])
            net(*inputs)
            torch.cuda.synchronize()
            start=time.monotonic()
            if arm in model.ARMS[:3]:
                a,logit=net.transfer(*inputs)
                prob=logit.sigmoid()
                out=a@net.rot.T
                masked=(a*(prob>.5))@net.rot.T
            else:
                out=net(*inputs)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            def extract(y):
                return y.reshape(len(menu.POLICIES),m,16)[:,n:]
            p=out.cpu().numpy().astype(float)*q["sd"]
            preds[name+".Raw"]=extract(p)
            start=time.monotonic()
            adjusted=[]
            for j in range(len(menu.POLICIES)):
                take=slice(j*m,(j+1)*m)
                calibrated,_=calibration.calibrate(p[take],q["feat"][take],q["sd"][take],q["cal_y"])
                adjusted.append(calibrated)
            preds[name+".Cal"]=np.stack(adjusted)
            cal_time=time.monotonic()-start
            if arm in model.ARMS[:3]:
                preds[name+".Gate"]=extract(masked.cpu().numpy().astype(float)*q["sd"])
            if arm=="Transfer":
                preds[b+".diag.prob"]=extract(prob.cpu().numpy().astype(float))
            receipt[name]=dict(sha=r["sha"],seconds=elapsed,step=r[b+"_step"],cal_seconds=cal_time)
    for a in preds.values():
        if a.shape!=(len(menu.POLICIES),prepare.TEST[t],16) or not np.isfinite(a).all():
            raise ValueError("output")
    p=root/"pred"/f"{t}.{slot}.npz"
    save(p,**preds)
    record=dict(sha=sha(p),query=digests,task=t,slot=slot,results=receipt)
    p.with_suffix(".json").write_text(json.dumps(record,allow_nan=False))
    print("predicted",t,slot,flush=True)

def run(root,slot,selected=None):
    train.setup(slot)
    if (root/"labels").exists() or (root/"seal.json").exists():
        raise ValueError("already labeled")
    for t in prepare.TASKS:
        if selected is None or t==selected:
            infer(root,t,slot)
    print("INFER COMPLETE",slot,selected or "all",flush=True)

if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
