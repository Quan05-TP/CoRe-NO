"""Old public development and preselected samples of official training trajectories."""
import sys
import numpy as np
from pathlib import Path
from ..h15 import multi,pack
from ..h15.ranges import read,sha,npfile,write
from ..h17 import archive as prior
from . import geometry
GROUPS={k:v for k,v in prior.GROUPS.items()if k in ('pressure','maze','ocean')}
SIZES={**{k:prior.SIZES[k]for k in (*GROUPS,'heating')},**{k:128 for k in ('Wave-Layer','Wave-Gauss')}}
PLANS=geometry.PLANS

def make(source,dev,root):
    from . import pdegym
    dest=root/'development'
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
        hot=[]
        for i in range(8):
            key="train/therm%02d.npz"%i
            t=read(dev/"cache"/key)
            y=read(dev/"reference"/key)["y"]
            hot.append(np.column_stack((geometry.histories(t["x"][:,-13:])[name],y)))
        buf["heating"]=np.vstack(hot)
        for k in pdegym.PDE:
            x=np.stack([read(root/k/"training"/f"{i}.npz")["scalar"]for i in range(128)])
            a=geometry.histories(x[:,-15:-2])[name]
            y=(x[:,-1]-x[:,-2])[:,8:12,8:12].reshape(-1,16)
            buf[k]=np.column_stack((a,y))
        if name=="Thermal1Now":
            old=read(dev/"development"/("thermal_"+name+".npz"))
            if not np.array_equal(buf["heating"],np.column_stack((old["x"],old["y"]))):raise ValueError("history")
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
