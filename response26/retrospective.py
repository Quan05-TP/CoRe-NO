"""Exposed H24 outcomes for a last small-data development check.

Only old trajectories with published aggregate results. No H25 or
H26 evaluation case participates. Load official geometry, verify each
cache and precompute case order and historical physical targets.
"""
from pathlib import Path
import json,sys
import numpy as np
from . import material as Q
I,H=Q.I,Q.H
GROUPS=("OldLayer","OldGauss","OldDedalus")
LENGTH=(240,240,3200)
SLICES={k:slice(sum(LENGTH[:i]),sum(LENGTH[:i+1]))for i,k in enumerate(GROUPS)}


def prepare(archive,dest):
    assert archive.name=="CoReNO-H24"
    folder=archive/"sealed"
    old=json.loads((Path(__file__).parents[1]/"observatory"/"h22"/"geometry.json").read_bytes())
    loc={tuple(x):i for i,x in enumerate(old["grid"])}
    pos=np.stack([I.sites()[I.arrays()[m]]for m in H.MODES])
    indices=np.array([[loc[tuple(x)]for x in g]for g in pos])
    inputs,targets=[],[]
    for j,name in enumerate(("Wave-Layer","Wave-Gauss","Dedalus")):
        top=folder/name
        offset=0 if j==2 else 2484
        num=800 if j==2 else 240
        for k in range(offset,num+offset):
            proof=json.loads((top/"proof"/f"{k}.json").read_bytes())
            a,b=[top/q/f"{k}.npz" for q in ("cache","reference")]
            assert H.checksum(a)==proof["input"]and H.checksum(b)==proof["response"]
            with np.load(a,allow_pickle=False)as p,np.load(b,allow_pickle=False)as t:
                x,y=p["x"],t["delta"]
            if j==2:
                assert x.shape==(4,124)and proof["cuts"]==[17,42,67,92]
                assert y.shape==(4,6,10,10)
                inputs.append(x[:,indices])
                targets.append(y[:,-4:,3:7,:].reshape(4,160))
            else:
                assert 9492<=proof["global_id"]<9732
                assert x.shape==(13,20,20)and y.shape==(6,10,10)
                i,l,u=pos.transpose(2,0,1)
                inputs.append(x[u+12,i,l][None])
                targets.append(y[-4:,3:7,:].reshape(1,160))
    x=np.concatenate(inputs).astype("f4")
    y=np.concatenate(targets).astype("f4")
    assert x.shape==(sum(LENGTH),2,75)and np.array_equal(x[:,0,:16],x[:,1,:16])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    if not dest.exists():
        H.dump(dest,x=x,y=y)
    with np.load(dest,allow_pickle=False)as v:
        assert np.array_equal(x,v["x"])and np.array_equal(y,v["y"])
    print("exposed",x.shape,y.shape,I.tag(x),I.tag(y))


if __name__=="__main__":
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
