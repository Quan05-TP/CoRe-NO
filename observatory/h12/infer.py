"""Unlabeled-only deployment. Each policy has its own calibration and choices."""
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
from observatory.h11 import model as previous
from observatory.inputs import TASKS,fold,sha,save
from . import model,train,prepare

BUDGETS=("clock","steps")
def arr(v):
    return torch.as_tensor(v,device="cuda")


def support(c,q):
    def feature(z,p):
        return previous.features(arr(z),arr(p))
    out=np.empty(len(q["z"]))
    cal=np.empty((len(c["layouts"]),48))
    for j in range(len(c["layouts"])):
        ix=np.flatnonzero(q["layout"]==j)
        z=feature(c["z"][j],c["prior"][j])
        query=feature(q["z"][ix],q["SpectralProbe"][ix])
        r=previous.support(z[:384],z[384:432],torch.cat((z[432:],query))).cpu().numpy()
        out[ix],cal[j]=r[48:],r[:48]
    return out.astype("f4"),cal.astype("f4")


def tensor_inputs(c,q,ratio,cal):
    kb=np.concatenate([c[p][432:] for p in prepare.ARMS])
    ix=np.tile(np.arange(432,480),len(prepare.ARMS))
    mix=lambda k,v:arr(np.concatenate([c[k][kb,ix],q[v]]))
    z=mix("z","z")
    prior=mix("prior","SpectralProbe")
    ids=arr(np.r_[kb,q["layout"]].astype("i8"))
    r=arr(np.r_[cal[kb,ix-432],ratio])
    return (z,ids,prior,mix("feat","feat")),r,c["y"][kb,ix]


def outputs(m,tensors,ratio,selected,diag=False):
    z,ids,prior,feat=tensors
    pred,d=m(*tensors)
    chosen=pred if selected else prior
    values={"Updated":pred,"Selected":chosen,"Guard":previous.guarded(chosen,prior,ratio)}
    risk={}
    if diag:
        a,mix=d["candidates"],d["mix"]
        raw=(a*mix).sum(2)
        dispersion=((a.square()*mix).sum(2)-raw.square()).clamp_min(0.)
        # Convert to observation-normalized squared change. No target signal.
        est=(mix*d["gain"]).sum(2)*d["scale"].squeeze(2).square()+dispersion
        risk=dict(confidence=d["confidence"],estimate=est,
                  transport=mix[:,:,-1],analytic=feat[:,:,7])
        values["NoTransport"]=m.patch(prior,raw-a[:,:,-1]*mix[:,:,-1])
        values["NoAbstain"]=m.patch(prior,raw/d["confidence"].clamp_min(1.e-6))
        values["Positive"]=m.patch(prior,raw*(est>0))
    return values,risk


def to_numpy(t):
    return t.cpu().numpy().astype("f8")


@torch.no_grad()
def infer(root,task,seed):
    t=fold(task)
    fcache=root/"cache"/(t+".npz")
    fquery=root/"query"/(task+".npz")
    c,q=prepare.read(fcache),prepare.read(fquery)
    ratio,cal=support(c,q)
    tensors,all_ratio,truth=tensor_inputs(c,q,ratio,cal)
    mu,sd=q["mu"],q["sd"]
    forecasts,stats,meta={},{"support":ratio,"layout":q["layout"]},{}
    k=len(truth)
    for arm in model.ARMS:
        r=train.receipt(root,t,arm,seed)
        pt,_=train.paths(root,t,arm,seed)
        weights=torch.load(pt,map_location="cpu",weights_only=True)
        m=model.Reader(arm,c["layouts"]).cuda().eval()
        for key in BUDGETS:
            m.load_state_dict(weights[key])
            selected=r[key+"_step"]>0
            # Exclude calibration, layout decisions and the shared support test
            # from these synchronized model-only prediction timings.
            test=tuple(v[k:] for v in tensors)
            m(*test)
            torch.cuda.synchronize()
            start=time.perf_counter()
            m(*test)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            values,details=outputs(m,tensors,all_ratio,selected,arm=="gain")
            prefix=key+"."+arm
            meta[prefix]=dict(selected=selected,sha=r["sha"],seconds=elapsed)
            for action,p in values.items():
                forecasts[prefix+"."+action]=to_numpy(p[k:])*sd+mu
            if details:
                for name,v in details.items():
                    stats[key+"."+name]=to_numpy(v[k:])
    if any(v.shape!=(len(sd),2,100) or not np.isfinite(v).all() for v in forecasts.values()):
        raise ValueError("prediction")
    if not all(np.isfinite(v).all() for v in stats.values()):
        raise ValueError("diagnostics")
    stem=f"{task}.{seed}"
    p=root/"pred"/(stem+".npz")
    save(p,**forecasts,**stats)
    receipt=dict(query=sha(fquery),cache=sha(fcache),pred=sha(p),seed=seed,task=task,arms=meta)
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(receipt,allow_nan=False))
    tmp.replace(p.with_suffix(".json"))
    print("inferred",stem,flush=True)


def run(root,slot):
    train.setup(slot)
    if (root/"labels").exists() or (root/"seal.json").exists():
        raise ValueError("already sealed or labeled")
    for task in TASKS:
        infer(root,task,slot)
    print("INFER COMPLETE",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
