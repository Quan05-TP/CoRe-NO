"""Register held environments and read identical six- and eight-source splits.

The held-out samples are absent from the training and nomination functions.
"""
import sys,json,time
from pathlib import Path
import numpy as np,torch
from observatory.h15 import panels,pack
from observatory.h15.ranges import read,write,sha
from observatory.h16 import supply
ORIGINAL=tuple(supply.NAMES)
COMPACT=("cavity","corridor")
def check(root):
    history=json.loads((root/"supply.json").read_bytes())
    if set(history)!=set(ORIGINAL):raise ValueError("H16 source inventory")
    for name,rec in history.items():
        for key,digest in rec["digests"].items():
            f=root/"panels"/name/(key+".npy")
            if pack.get_digest(f)!=digest:raise ValueError(name)
    return history
def cross(x1,x2):
    # Each reader gets only one view, never the concatenation.
    if not torch.equal(x1[:,:16],x2[:,:16]):raise ValueError("different pilots")

def groups(x,y,m,device,limit=4096):
    if len(x)!=len(y)or len(m)!=len(x):raise ValueError("rows")
    out={}
    for j,s in enumerate(("dev","design","cal","fit")):
        take=np.flatnonzero(m==j if j<3 else m>=3)
        if s=="dev" and len(take)>limit:take=take[np.linspace(0,len(take)-1,limit,dtype=int)]
        out[s]=tuple(torch.as_tensor(buf[take].copy(),device=device)for buf in (x,y))
    return out
def row(root,name,plan,device="cuda"):
    base=root/"panels"/name
    x=np.load(base/(plan+".npy"),mmap_mode="r")
    meta=np.load(base/"meta.npy")
    if x.shape!=(len(meta),75)or meta.shape[1]!=19:raise ValueError("shapes")
    return groups(x,meta[:,:16],meta[:,16],device)

if __name__=="__main__":
    old=Path(sys.argv[1])
    t=time.monotonic()
    h=check(old)
    print("shared",len(h),sum(q["n"]for q in h.values()),time.monotonic()-t)
