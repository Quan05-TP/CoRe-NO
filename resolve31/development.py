"""Cross-solver validation of the source-conditioned decision. Development only."""
import numpy as np
import torch
from pathlib import Path
from continuum25 import intake as I
from escape30 import scenes,laws,rollout,curriculum
from . import scatter,stokes,pilot
from inverse29 import generators
MODE=pilot.MODE


def family(folder,archive):
    # Build separate support, fit and validation groups. A single
    # integrated state never contributes to both estimation and scoring.
    def generated(k):
        return pilot.cached(folder,"acou"+str(k),lambda:scatter.generate(
            MODE,2048,"cuda",k))
    a=torch.cat([generated(k)for k in (3122051,3122081,3122091)])
    b=pilot.cached(folder,"stokes3142058",lambda:stokes.generate(MODE,2048,"cuda",3142058))
    c=pilot.cached(folder,"conv3170015",lambda:rollout.generate(MODE,4096,"cuda",3170015))
    # Include different signed fronts, jets and periodic-like traces.
    with np.load(archive)as z:
        v=[torch.as_tensor(z["design_"+k+"_"+MODE],device="cuda")for k in I.FAMILIES]
    z=scenes.bank(MODE,1024,"cuda",3188307)
    e=generators.bank(MODE,1024,"cuda",3195555)[1]
    return [*v,*z,e,a,b,c]


def arrays(folder,archive):
    # Keep all four actions in each memory quartet. Reserve one random
    # member of each other quartet for learning risk and calibration.
    with curriculum.exact():
        blocks=family(folder,archive)
    values=[]
    for j,u in enumerate(blocks):
        x=torch.arange(len(u),device=u.device)
        c=len(x)//4
        v=u[x,x%4]
        values.append((u[:c].flatten(0,1),v[c:-c],v[-c:]))
    x,y,g,k,run=pilot.cases(folder)
    cols=[]
    for parts in zip(*values):
        whole=torch.cat(parts)
        cols.append((whole[:,:75].contiguous(),whole[:,75+I.CORE].contiguous()))
    return (*cols,(x,y),g,k,run)


def key(folder):
    return folder/"decisions"


def write(name,**values):
    if name.exists():return
    path=name.with_suffix(".part")
    with path.open("wb")as fp:
        np.savez(fp,**{k:v.cpu().numpy()for k,v in values.items()})
    path.replace(name)


@torch.no_grad()
def prepare(folder,archive):
    torch.set_num_threads(1)
    root=key(folder)
    root.mkdir(exist_ok=True)
    with curriculum.exact():
        memory,fit,cal,evaluate,*groups=arrays(folder,archive)
        for name,(x,y) in zip(("memory","fit","cal","evaluate"),(memory,fit,cal,evaluate)):
            print("start",name,len(x),flush=True)
            write(root/(name+".npz"),x=x,y=y)
        write(root/"question.npz",grid=groups[0],band=groups[1],cluster=groups[2])
        torch.cuda.empty_cache()
        bank=laws.make(MODE,"cuda",samples=(65536,32768),cheap=True)
        print("bank",torch.cuda.memory_allocated(),flush=True)
        for name,(x,y) in zip(("fit","cal","evaluate"),(fit,cal,evaluate)):
            path=root/(name+"_physical.npz")
            if not path.exists():
                d=laws.context(x,bank,batch=32)
                write(path,**{str(i):a for i,a in enumerate(d)})
            print("physical",name,torch.cuda.max_memory_allocated(),flush=True)


def read(folder,name,device="cuda"):
    root=key(folder)
    def load(s,keys=None):
        with np.load(root/(s+".npz"))as z:
            return tuple(torch.as_tensor(z[k],device=device)for k in (keys or z.files))
    if name in ("memory","question"):
        return load(name)
    return (*load(name),load(name+"_physical",[str(k)for k in range(15)]))


if __name__=="__main__":
    import sys
    prepare(*map(Path,sys.argv[1:]))
