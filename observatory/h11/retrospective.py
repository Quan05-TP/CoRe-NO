"""Exploratory frozen-reader replay on previously scored H10 trajectories.

Never uses H11 target fields. Train only on source folds. Evaluate at equal
update counts to isolate the cost of fallback, amplitude and direction.
"""
import os
if __name__=="__main__":
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from observatory import inputs
from pathway.train import objective
from . import train,model,prepare,score,infer

def fit(c,name,seed):
    torch.manual_seed(seed)
    rng=torch.Generator(device="cuda").manual_seed(104+seed)
    source,val=train.data(c)
    m=model.Reader(name,c["layouts"]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0005,fused=True)
    prior=float(objective(val[2],val[3]))
    best=float("inf")
    for update in range(1,129):
        batch=torch.randint(len(source[0]),(32,),device="cuda",generator=rng)
        z,j,p,y=[a[batch] for a in source]
        opt.zero_grad(set_to_none=True)
        loss=objective(m(z,j,p),y)
        loss.backward()
        opt.step()
        if update in (16,32,64,128):
            with torch.no_grad():
                v=float(objective(m.eval()(*val[:3]),val[3]))
                if v<best:
                    best,state=v,train.state(m)
                m.train()
    m.load_state_dict(state)
    return m.eval(),best<prior

def query(root,t,p):
    x=inputs.query(root,t)
    z,j=prepare.selected(x,p,"Active")
    z,mu,sd=prepare.normalize(z)
    prior=np.full((len(z),2,100),np.nan,dtype="f4")
    trace=np.full((len(z),2,100),np.nan)
    for k in np.unique(j):
        xy=p.layouts[k]
        a=prepare.grid(z[j==k],xy)
        with inputs.layout(xy):
            prior[j==k]=inputs.physical.predict(a)["SpectralProbe"]
            trace[j==k]=inputs.bank.predict(a)[0]
    assert np.isfinite(prior).all() and np.isfinite(trace).all()
    return dict(z=z,layout=j,SpectralProbe=prior,mu=mu,sd=sd,Trace=trace)

def run(root,cache):
    if inputs.sha(root/"selection.json")!="36d5b1edd082d03b010fa720d66fcab802bba3620a1accbf17878309e87c7a6e":
        raise ValueError("expected H10 selection")
    if inputs.sha(root/"labels/manifest.json")!="2f96de7df63826dda1b7eb529b8ede71075e7c7915e6bf85077759f406661dae":
        raise ValueError("expected H10 labels")
    if inputs.sha(root/"source/manifest.json")!="fcae41b58adff477be1736e8ffa7e1956098e5e8263bb9c4f380b96e504db72d":
        raise ValueError("source manifest")
    if (cache/"labels").exists() or inputs.sha(cache/"source/manifest.json")!=inputs.sha(root/"source/manifest.json"):
        raise ValueError("use a separate cache made from H10 sources")
    manifest=json.loads((root/"labels/manifest.json").read_bytes())
    train.setup(0)
    for f in inputs.FOLDS:
        p=prepare.fit_policy(root,f)
        c=prepare.read(cache/"cache"/(f+".npz"))
        assert np.array_equal(p.layouts,c["layouts"])
        networks={a:[fit(c,a,s) for s in range(3)] for a in ("full","shrink","nocheck","H10","FNO","ConvGRU","UNet")}
        for t in (task for task in inputs.TASKS if inputs.fold(task)==f):
            q=query(root,t,p)
            ratio,cal=infer.support(c,q)
            full,tau,truth=infer.tensor_inputs(c,q,ratio,cal)
            z,j,prior=(a[len(truth):] for a in full)
            values={"SpectralProbe":[prior]*3,"Trace":[infer.arr(q["Trace"])]*3}
            mismatch=[]
            with torch.no_grad():
                for a,models in networks.items():
                    for m,selected in models:
                        preds,d=infer.outputs(m,(z,j,prior),tau[len(truth):],selected,a=="full")
                        if d:
                            mismatch.append(infer.to_numpy(d["mismatch"]).reshape(-1))
                        for k,v in preds.items():
                            values.setdefault(a+"."+k,[]).append(v)
            fpath=root/"labels"/(t+".test.npz")
            assert inputs.sha(fpath)==manifest[fpath.name]["sha256"]
            lab=prepare.read(fpath)
            assert np.array_equal(lab["group"],prepare.read(root/"queries"/fpath.name)["group"])
            errors={}
            for k,v in values.items():
                pred=infer.to_numpy(torch.stack(v))*q["sd"]+q["mu"]
                errors[k]=score.evaluate(pred,lab["y"].astype("f8"))[0]["center"]
            e={k:float(v.mean()) for k,v in errors.items()}
            excess=(errors["full.Updated"]-errors["SpectralProbe"]).mean(0)
            def conditional(mask):
                return float(excess[mask].mean()) if mask.any() else None
            print(json.dumps(dict(task=t,rejected=int((ratio>1).sum()),
                 selected={a:sum(int(keep) for m,keep in ns) for a,ns in networks.items()},
                 support=score.correlation(ratio,excess),mismatch=score.correlation(np.mean(mismatch,0),excess),
                 outside=conditional(ratio>1),inside=conditional(ratio<=1),errors=e),allow_nan=False),flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("h10",type=Path)
    arg.add_argument("cache",type=Path)
    a=arg.parse_args()
    run(a.h10,a.cache)
