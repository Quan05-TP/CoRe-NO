"""Paired source-only protocol. The trainer receives 75 readings per query."""
import hashlib
import json
import argparse
from pathlib import Path
import numpy as np

TASKS = ("CFD","Acoustic","RB")
SEEDS = tuple(range(8))
# Uniform arclength sites immediately outside the central blind square.
ring = [(4,j) for j in range(4,15)]+[(i,15) for i in range(4,15)]
ring += [(15,j) for j in range(15,4,-1)]+[(i,4) for i in range(15,4,-1)]
MASK = np.zeros((20,20),bool)
for k in range(15):
    MASK[ring[round(k*44/15)]] = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(raw, public):
    public.mkdir(exist_ok=True,parents=True)
    pins = {}
    for t in TASKS:
        doc = json.loads((raw/(t+".source.json")).read_bytes())
        seen = set()
        for s,n in (("train",192),("val",48),("test",64)):
            name = f"{t}.{s}.npz"
            info = doc["splits"][s]
            if sha(raw/name)!=info["sha256"]:
                raise ValueError(name)
            with np.load(raw/name,allow_pickle=False) as d:
                groups = set(d["group"].tolist())
                if groups.intersection(seen) or len(groups)!=n or groups!=set(info["ranges"]):
                    raise ValueError("repeated or missing trajectory")
                seen.update(groups)
                x = d["x"]
                if (x.shape!=(n,5,20,20) or not np.isfinite(x).all()
                        or np.any(x[:,:,5:15,5:15])):
                    raise ValueError("invalid exterior archive")
                arrays = dict(readings=x[:,:,MASK])
                if s!="test":
                    y = d["y"]
                    if y.shape!=(n,2,100) or not np.isfinite(y).all():
                        raise ValueError("invalid training target")
                    arrays["y"] = y
                np.savez(public/name, **arrays)
            pins[name] = [info["sha256"],sha(public/name)]
    (public/"manifest.json").write_text(json.dumps(pins,sort_keys=True,indent=2)+"\n")


def fetch(public,t):
    if t not in TASKS:
        raise ValueError(t)
    pins = json.loads((public/"manifest.json").read_bytes())
    results,used = [],{}
    for s in ("train","val","test"):
        src = [t] if s=="test" else [p for p in TASKS if p!=t]
        z,y = [],[]
        for p in src:
            name = f"{p}.{s}.npz"
            used[name] = sha(public/name)
            if used[name]!=pins[name][1]:
                raise ValueError("changed input "+name)
            with np.load(public/name,allow_pickle=False) as f:
                z.append(f["readings"])
                if s!="test":
                    y.append(f["y"])
                elif f.files!=["readings"]:
                    raise ValueError("test fields")
        z = np.concatenate(z).astype(float)
        mu = z[:,-1:].mean(2,keepdims=True)
        scale = np.sqrt(((z-mu)**2).mean((1,2),keepdims=True)).clip(1.e-8)
        fields = np.zeros((len(z),5,20,20),np.float32)
        fields[:,:,MASK] = (z-mu)/scale
        results.append(fields)
        if s=="test":
            results += [mu,scale]
        else:
            results.append(((np.concatenate(y)-mu)/scale).astype("f4"))
    return (*results,used)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("public",type=Path)
    a=p.parse_args()
    export(a.raw,a.public)
