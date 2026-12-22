"""Exploratory public-data replay on already scored H10 trajectories only."""
import os
if __name__=="__main__":
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name]="1"
import argparse
import json
from pathlib import Path
import numpy as np
from observatory import inputs,design,calibrate
from . import policy,prepare,rescue

def designs():
    p=policy.Policy(np.zeros(6))
    pilot=rescue.ids(p.first)
    union=rescue.ids(np.unique(p.layouts.reshape(-1,2),axis=0))
    h=np.hstack([rescue.hidden(i,union,4) for i in range(23000,23016)])
    nominal=rescue.basis(23016,1024)*np.sqrt(2./1024)
    prior=np.hstack((nominal,h/np.sqrt(h.shape[1])))
    return {k:design.SITES[sorted(rescue.pick(f,pilot,.05))] for k,f in (("Base",nominal),("Joint",prior))}

def predict(z,xy):
    z,mu,sd=prepare.normalize(z)
    q=prepare.grid(z,xy)
    with inputs.layout(xy):
        a=inputs.physical.predict(q)["SpectralProbe"].astype("f4")
        b=inputs.bank.predict(q)[0]
    return {key:(v*sd+mu) for key,v in (("SpectralProbe",a),("Trace",b))}

def replay(base):
    # Hard stop before reading any response from a different benchmark.
    if inputs.sha(base/"selection.json")!="36d5b1edd082d03b010fa720d66fcab802bba3620a1accbf17878309e87c7a6e":
        raise ValueError("only the already scored H10 draw is allowed")
    if inputs.sha(base/"labels/manifest.json")!="2f96de7df63826dda1b7eb529b8ede71075e7c7915e6bf85077759f406661dae":
        raise ValueError("H10 response manifest")
    manifest=json.loads((base/"labels/manifest.json").read_bytes())
    choices=designs()
    for t in inputs.TASKS:
        x=inputs.query(base,t)
        p=prepare.fit_policy(base,inputs.fold(t))
        values={}
        for name,xy in choices.items():
            values[name]=predict(design.read(x,xy),xy)
        for arm in prepare.ARMS:
            z,j=prepare.selected(x,p,arm)
            v={a:np.full((len(x),2,100),np.nan) for a in ("Trace","SpectralProbe")}
            for k in np.unique(j):
                for a,b in predict(z[j==k],p.layouts[k]).items():
                    v[a][j==k]=b
            values[arm]=v
        f=base/"labels"/(t+".test.npz")
        if inputs.sha(f)!=manifest[f.name]["sha256"]:
            raise ValueError(t)
        lab=prepare.read(f)
        if not np.array_equal(lab["group"],prepare.read(base/"queries"/f.name)["group"]):
            raise ValueError("ordering")
        y=lab["y"].astype("f8")
        def delta(v):
            return (v[:,1]-v[:,0])[:,calibrate.CENTER]
        def err(v):
            return np.sqrt(np.mean((delta(v)-delta(y))**2,1))
        for a in ("Trace","SpectralProbe"):
            errors={k:err(v[a]) for k,v in values.items()}
            if not np.isfinite(list(errors.values())).all():
                raise ValueError("nonfinite prediction")
            print(t,a,len(y),*[f"{k}={v.mean():.8g}" for k,v in errors.items()],
                  "Joint_vs_Base=%.4f"%(100*(1-errors["Joint"].mean()/errors["Base"].mean())),
                  "Joint_vs_Geometry=%.4f"%(100*(1-errors["Joint"].mean()/errors["Geometry"].mean())),
                  "Joint_vs_Active=%.4f"%(100*(1-errors["Joint"].mean()/errors["Active"].mean())),
                  "Joint_wins_vs_Base=%d"%(errors["Joint"]<errors["Base"]).sum(),flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("h10",type=Path)
    replay(arg.parse_args().h10)
