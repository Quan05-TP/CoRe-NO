"""Curator only. Release shuffled exterior candidates, no IDs, scale or answers."""
from pathlib import Path
import json,sys
import numpy as np
from .collect import roster,U0,U1
from .stream import GRID,N
from ..h15.ranges import sha,read,write,npfile

COHORT="c514b45eb566593293939de8330b0a1883c8ed98e30e77cde609be2aed82486c"
ROWS=432

def order():
    return np.random.default_rng(19819).permutation(ROWS)

def source(root):
    raw=(root/"cohort.json").read_bytes()
    if sha(raw)!=COHORT:raise ValueError("altered roster")
    entries=json.loads(raw)["entries"]
    if [(q["key"],q["index"],q["n"])for q in entries]!=list(roster()):raise ValueError("rows")
    return entries

def export(root,out):
    x,z,t=np.asarray(GRID).T
    cols=[]
    for q in source(root):
        n=q["n"]
        f=root/q["key"]/"cache"/(str(q["index"])+".npz")
        if sha(f.read_bytes())!=q["proof"]["input"]:raise ValueError("input")
        field=read(f)["x"].reshape(n,13,20,20)
        if field[:,:,5:15,5:15].any():raise ValueError("hidden")
        cols.append(field[:,t+12,x,z])
    a=np.vstack(cols)[order()]
    if a.shape!=(ROWS,N) or not np.isfinite(a).all() or len(np.unique(a,axis=0))!=ROWS:
        raise ValueError("exterior queries")
    if len(np.unique(a[:,:16],axis=0))!=ROWS:raise ValueError("duplicate pilot")
    if (np.ptp(a[:,:16],axis=1)==0).any():raise ValueError("zero pilot")
    f=out/"table.npz"
    npfile(f,x=a)
    write(out/"blind.json",dict(rows=ROWS,cohort=COHORT,table=sha(f.read_bytes())))
    print(sha((out/"blind.json").read_bytes()),sha(f.read_bytes()))

if __name__=="__main__":export(Path(sys.argv[1]),Path(sys.argv[2]))
