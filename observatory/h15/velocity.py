"""Additional velocity histories for the mechanistic audit."""
from pathlib import Path
import numpy as np
import sys
from .ranges import npfile,read
from . import paired

def curate(root,previous,name):
    d=read(root/"wide"/(name+".npz"))
    stations=paired.SITES.T
    def reduce(x):
        return x[...,stations[0],stations[1]]
    if name in ("Acoustic","MoreWave"):
        rows=[]
        for g in d["group"]:
            f=root/"acoustic"/"parts"/g
            v=np.concatenate([read(f/f"1.{t}.npz")["x"]for t in (42,45,48)])
            rows.append(reduce(v[::-1]))
        vel=np.stack(rows)
    elif name in ("oldAcoustic","oldRB"):
        p=previous/("acoustic"if name=="oldAcoustic"else "convection")
        v=np.concatenate([read(p/(k+".npz"))["x"]for k in ("train","val","cal","test")])
        vel=reduce(v[:,-1:3:-1,1:])
    else:
        from ident.crossfield import _exterior
        from .rbc import RA
        part={"oldDev":"dev","RB":"test","FreshRB":"train","MoreRB":"extra"}[name]
        rows=[]
        for ra in RA:
            x=[]
            for t in range(41,32,-1):
                a=read(root/"rbc"/"frames"/part/str(ra)/f"{t}.npz")["data"]
                x.append(reduce(np.stack([_exterior(a[:,2]),_exterior(a[:,0])],1)))
            rows.append(np.stack(x,1))
        vel=np.concatenate(rows)
    if vel.shape!=(len(d["x"]),9,2,len(paired.SITES)) or not np.isfinite(vel).all():
        raise ValueError(vel.shape)
    npfile(root/"velocity"/(name+".npz"),velocity=vel.astype("f4"),group=d["group"])

if __name__=="__main__":
    for name in sys.argv[3:]:
        curate(Path(sys.argv[1]),Path(sys.argv[2]),name)
        print("velocity",name,flush=True)
