"""Locked blind table. This module does not know target file locations."""
from hashlib import sha256
import json
import numpy as np
from pathlib import Path
from ..h21 import exterior
from . import bank as B

MANIFESTS=(
    ("blind.json","table.npz",928,"56dd2bd6bc37fd37e15eb35609e4af7413d7b8775399b032933672f8b0ffa244"),
    ("extra.json","extra.npz",173,"29213ec518da609117ec465b586aefbfcbbc78cc65b5d3815c88412923949463"),
)
COUNT=sum(v[2]for v in MANIFESTS)
digest=exterior.digest

def permutation():
    return np.random.default_rng(2192121).permutation(COUNT)

def release(folder,pin=True):
    data=[]
    for name,table,n,code in MANIFESTS:
        if digest(folder/name)!=code:raise ValueError("manifest")
        m=json.loads((folder/name).read_bytes())
        if m['n']!=n or digest(folder/table)!=m['table']:raise ValueError("exteriors")
        with np.load(folder/table,allow_pickle=False)as z:
            if z.files!=["x"]:raise ValueError("fields")
            x=z["x"]
        if x.shape!=(n,124)or not np.isfinite(x).all():raise ValueError("shape")
        data.append(x)
    x=np.concatenate(data)[permutation()].astype("<f4")
    if len(np.unique(x[:,:16],axis=0))!=len(x)or np.ptp(x[:,:16],axis=1).min()<=0:
        raise ValueError("pilots")
    if pin and sha256(x.tobytes()).hexdigest()!=PANEL:raise ValueError("shuffle")
    return x

def pilots(x):
    return set(u.tobytes()for u in x[:,:16].astype("<f4"))

def check_disjoint(folder,other):
    local=release(folder)
    test=pilots(local)
    if test & pilots(exterior.release(other)):raise ValueError("H21 collision")
    return len(test)

PANEL="dbd82878692748efa08d74e6ffd73bfb75a0a2dd9c3ccbcd9a0bd30a91d6d961"
