"""Partition simulated trajectories by independent generation batches."""
import numpy as np
from pathlib import Path
from . import plans
import torch

N={"wave":128,"flow":92}
FAMILIES=("wave","flow")

def paths(root,kind,part="fit",pilot=False):
    files=[]
    for k in range(N[kind]):
        stage=("dev" if k%16==0 else "design" if k%16==1 else
               "cal" if k%16==2 else "fit")
        if stage!=part and part!="all":continue
        for slot in range(8):
            target=root/kind/f"s{slot:02d}.{k:04d}.npz"
            if pilot and (k>=11 or not target.exists()):continue
            files.append(target)
    if not files:raise ValueError("no samples "+kind+" "+part)
    return files

def arrays(files,device,view=False):
    total=sum(1024 if f.parent.name=="wave"else 512 if int(f.stem[4:])<52 else 384 for f in files)
    x=np.empty((total,len(plans.LAGS),len(plans.SITES)),dtype="f4")
    y=np.empty((total,16),dtype="f4")
    tags=[]
    pos=0
    for file in files:
        with np.load(file) as data:
            m=len(data["x"])
            if file.parent.name=="flow" and m!=int(data["proposed"]):
                raise ValueError("incomplete flow file")
            x[pos:pos+m]=data["x"]
            if file.parent.name=="flow" and "background" not in data:
                # Early files sampled the right anomaly but added half of
                # the conductive gradient in the output stage. Undo this
                # deterministic offset. The increment cancels it exactly.
                from .rolls import weights
                n=int(data["n"])
                z=weights(n//2,"cpu")@((torch.arange(n//2)+.5)/n)
                x[pos:pos+m]-=z.numpy()[plans.SITES[:,1]]
            y[pos:pos+m]=data["y"]
            if view:tags.append(data["truth"])
            pos+=m
    if pos!=total:raise ValueError((pos,total))
    return [torch.as_tensor(t,device=device)for t in [x,y]+([np.concatenate(tags)]if view else [])]

def load(root,kind,part,device="cuda",pilot=False):
    if kind in FAMILIES:
        return arrays(paths(root,kind,part,pilot),device)
    if not kind.startswith(("old","val")):raise ValueError("development data only")
    with np.load(root/"dev"/(kind+".npz")) as data:
        return [torch.as_tensor(data[key],device=device)for key in ("x","y")]

def read(z,index):
    return z.flatten(1).index_select(1,index)
def rms(x):
    return x.square().mean(-1,keepdim=True).clamp_min(1.e-16).sqrt()
def norm(x):
    x=x-x.mean(1,keepdim=True)
    sd=rms(x)
    return x/sd,sd
