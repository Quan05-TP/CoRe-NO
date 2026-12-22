"""Construct the fixed H17 development panels after the publication of H15.

No H16 blind files and no H17 evaluation inputs or targets are used.
Use previously scored endpoints to measure transfer and diagnosis.
"""
from pathlib import Path
import numpy as np
import sys
from ..h15 import pack,multi
from ..h15.ranges import read,npfile,sha,write
from .cohort import PLANS

GROUPS={"pressure":("Acoustic","MoreWave"),"maze":("Maze",),
        "ocean":("FreshRB","MoreRB","RB"),"legacy":("oldAcoustic",),
        "older":("oldRB",)}
SIZES=dict(pressure=400,maze=96,ocean=273,legacy=128,older=114,heating=40)
def make(source,dev,dest):
    tags={}
    for name in PLANS:
        take=multi.index(pack.layout(name))
        buf={}
        for label,cohort in GROUPS.items():
            obs=[];response=[]
            for k in cohort:
                x=read(source/"wide"/(k+".npz"))
                a=x["x"].reshape(len(x["x"]),-1)[:,take]
                if k.startswith("old"):y=x["y"]
                else:
                    d=read(source/"answers"/(k+".npz"))
                    if not np.array_equal(d["group"],x["group"]):raise ValueError("identity")
                    y=d["y"]
                obs.append(a)
                response.append(y)
            buf[label]=np.column_stack((np.vstack(obs),np.vstack(response)))
        d=read(dev/("thermal_"+name+".npz"))
        buf["heating"]=np.column_stack((d["x"],d["y"]))
        for key,n in SIZES.items():
            if buf[key].shape!=(n,91)or not np.isfinite(buf[key]).all():raise ValueError(key)
        f=dest/(name+".npz")
        npfile(f,**{k:v.astype("f4")for k,v in buf.items()})
        tags[name]=sha(f.read_bytes())
        print(name,tags[name])
    a,b=[read(dest/(n+".npz"))for n in PLANS]
    for k in SIZES:
        for region in (slice(None,16),slice(75,None)):
            if not np.array_equal(a[k][:,region],b[k][:,region]):raise ValueError("mismatched")
    write(dest/"validation.json",tags)
    print(sha((dest/"validation.json").read_bytes()))

def load(root,name,device="cuda"):
    import torch,json
    path=root/"development"/(name+".npz")
    tag=json.loads((root/"development"/"validation.json").read_bytes())[name]
    if sha(path.read_bytes())!=tag:raise ValueError("old cohort")
    d=read(path)
    return {k:torch.as_tensor(d[k],device=device).split((75,16),1)for k in SIZES}

if __name__=="__main__":make(*map(Path,sys.argv[1:]))
