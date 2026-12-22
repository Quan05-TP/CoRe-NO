"""Unlabeled-only deployment. Each policy has its own calibration and choices."""
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
from observatory import calibrate
from observatory.inputs import TASKS,fold,sha,save
from . import model,train,prepare

BUDGETS=("clock","steps")
def arr(v):
    return torch.as_tensor(v,device="cuda")


def support(c,q):
    def feature(z,p):
        return model.features(arr(z),arr(p))
    out=np.empty(len(q["z"]))
    cal=np.empty((len(c["layouts"]),48))
    for j in range(len(c["layouts"])):
        ix=np.flatnonzero(q["layout"]==j)
        z=feature(c["z"][j],c["prior"][j])
        query=feature(q["z"][ix],q["SpectralProbe"][ix])
        r=model.support(z[:384],z[384:432],torch.cat((z[432:],query))).cpu().numpy()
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
    return (z,ids,prior),r,c["y"][kb,ix]


def outputs(m,tensors,ratio,selected,diag=False):
    z,ids,prior=tensors
    pred=m(*tensors)
    chosen=pred if selected else prior
    values={"Updated":pred,"Selected":chosen,"Guard":model.guarded(chosen,prior,ratio)}
    risk={}
    if diag:
        d=m.body.diagnostics(z,m.layouts.index_select(0,ids),prior)
        risk={k:d[k] for k in ("risk","gate","shrink","capture","mismatch")}
        risk["used"]=((ratio<=1.) & selected).float()
        # Diagnostic intervention at inference with unchanged trained features.
        v=prior[:,1]-prior[:,0]
        mid=prior.mean(1)
        half=.5*(1-d["shrink"])*v
        no_direction=torch.stack((mid-half,mid+half),1)
        values["NoDirection"]=model.guarded(no_direction if selected else prior,prior,ratio)
    return values,risk


def to_numpy(t):
    return t.cpu().numpy().astype("f8")


def widths(values,details,truth,sd):
    # First four groups contain 48 separate source calibration histories each.
    pred=to_numpy(values["Guard"])
    raw=to_numpy(details["risk"])
    used=to_numpy(details["used"])
    scale=np.where(used[:,None]>0,raw,1.)
    def groups(k):
        n=len(sd)//len(prepare.ARMS)
        return slice(k*48,(k+1)*48),slice(k*n,(k+1)*n)
    out={}
    for label,s in (("model",scale),("constant",np.ones_like(scale))):
        all_radii=[]
        for i in range(len(prepare.ARMS)):
            a,b=groups(i)
            errors=calibrate.residual_ratio(pred[a],truth[a],s[a])
            radius=errors[:,calibrate.CENTER].max(1)
            quant=max(calibrate.quantile(g) for g in np.split(radius,2))
            all_radii.append(quant*s[len(truth):][b]*sd[b,0])
        out[label]=np.concatenate(all_radii)
    return out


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
            values,details=outputs(m,tensors,all_ratio,selected,arm=="full")
            prefix=key+"."+arm
            meta[prefix]=dict(selected=selected,sha=r["sha"],seconds=elapsed)
            for action,p in values.items():
                forecasts[prefix+"."+action]=to_numpy(p[k:])*sd+mu
            if details:
                for name,v in details.items():
                    stats[key+"."+name]=to_numpy(v[k:])
                for name,v in widths(values,details,truth,sd).items():
                    stats[key+"."+name]=v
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
