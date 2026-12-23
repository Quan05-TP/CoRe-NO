"""Reproduce the two H19 input arrays without any previously trained checkpoint.

The actual run also cross-checks historical arrays with repack.py. This
path permits a new lab to prepare an equivalent inventory without them.
"""
import sys
from pathlib import Path
import numpy as np
from ..h15 import pack,simulate
from ..h15.ranges import write
from .geometry import PLANS

def assert_open(root):
    if any((root/k).exists()for k in ("seal.json","supply.json","repack.json",
                "answers","reference","labels","response","mechanism","weights")):
        raise FileExistsError("a fresh run root with no previous inventory is required")

def inspect(root,src):
    target=root/"panels"/src
    meta=np.load(target/"meta.npy",mmap_mode="r")
    n=len(meta)
    if meta.shape!=(n,19)or not np.isfinite(meta).all():raise ValueError("metadata")
    if np.any(meta[:,16]!=meta[:,17]%16):raise ValueError("partition")
    a,b=[np.load(target/(k+".npy"),mmap_mode="r")for k in PLANS]
    if any(x.shape!=(n,75)or not np.isfinite(x).all()for x in (a,b)):raise ValueError("panel")
    if not np.array_equal(a[:,:16],b[:,:16]):raise ValueError("pilot")
    counts={s:int(np.sum(meta[:,16]==j if j<3 else meta[:,16]>=3))for j,s in
            enumerate(("dev","design","cal","fit"))}
    if sum(counts.values())!=n or min(counts.values())==0:raise ValueError(counts)
    return dict(arch=src,n=n,counts=counts,
                digests={k:pack.get_digest(target/(k+".npy"))for k in (*PLANS,"meta")})

def build(root):
    assert_open(root)
    seen={}
    out={}
    for src in simulate.MAIN:
        for k in range(pack.SETTINGS[src][0]):
            for j in range(8):
                with np.load(root/src/f"s{j:02d}.{k:04d}.npz")as d:
                    seed=int(d["seed"])
                if seen.setdefault(seed,k%16)!=k%16:raise ValueError("cross-split seed")
        pack.build(root,src,PLANS)
        pack.verify(root,src,PLANS)
        rec=inspect(root,src)
        write(root/"panels"/src/"audit.json",rec)
        out[src]=rec
    if sum(x["n"]for x in out.values())!=2424832:raise ValueError("unexpected population")
    write(root/"repack.json",out)
    print("REBUILT",sum(x["n"]for x in out.values()),len(seen),flush=True)

if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="pack":build(root)
    else:
        slot=int(sys.argv[2])
        if slot not in range(8):raise ValueError("slot")
        assert_open(root)
        for name in simulate.MAIN:simulate.simulate(root,slot,name)
