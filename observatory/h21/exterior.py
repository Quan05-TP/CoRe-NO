"""Locked union of query candidates. No curator imports or label paths."""
import json
import numpy as np
from hashlib import sha256

N=(432,1200,66)
BLIND=("e779e745369c7787e48c7cda46d1f9488996cb76911effa89623bce275d104c9",
       "f32def5981cbd731d88b56ac26a88d23d10f32379d76184bf734ebf07f4e8551",
       "41f0a0d57f7bf0bdb734efcce86f6aeefd0d265cd014bd7ee31018d1af17b4c4")
SIM={"fit.npz":"97a2ed8477324e6b432af13d73088faf3c73b3c7f476e8fd5545e46e0a3cfd5d",
     "motion.npy":"2e3ba749e668dca7f5ad14b902841014147ad88881cdf8d33c375c53b0e210f9",
     "dev.npz":"8a2e71ff910ebff5cec360ba70a6fbc578d6c411b8f58570745cb95d74c0a459",
     "design.npz":"7775ad9b72705a0e292907dc3bd2d5323c91542d5bc5b13b3fd2b189408761fa",
     "cal.npz":"3f98a7de12750ca58800929611013f951c71736ab5be4d6392ac07e081bbae0f"}

def digest(f):
    return sha256(f.read_bytes()).hexdigest()

def check(root):
    for name,h in SIM.items():
        if digest(root/name)!=h:raise ValueError(name)

def permutation():
    return np.random.default_rng(1113743).permutation(sum(N))

def release(paths):
    if len(paths)!=len(BLIND):raise ValueError("inputs")
    rows=[]
    for n,p,h in zip(N,paths,BLIND):
        f=p/"blind.json"
        if digest(f)!=h:raise ValueError("manifest")
        doc=json.loads(f.read_bytes())
        a=p/"table.npz"
        if digest(a)!=doc["table"]:raise ValueError("exterior")
        with np.load(a)as d:
            if d.files!=["x"]:raise ValueError("unexpected field")
            x=d["x"]
        if x.shape!=(n,124)or not np.isfinite(x).all():raise ValueError("shape")
        rows.append(x)
    y=np.concatenate(rows)[permutation()].astype("f4")
    if len(np.unique(y[:,:16],axis=0))!=len(y):raise ValueError("repeated pilot")
    if (np.ptp(y[:,:16],axis=1)==0).any():raise ValueError("constant pilot")
    if sha256(y.tobytes()).hexdigest()!="432d8d6afa229716d2931dece428ae5b141a9a228abd7f8a0a7fa126ebd40fa1":
        raise ValueError("joint row order or precision")
    return y
