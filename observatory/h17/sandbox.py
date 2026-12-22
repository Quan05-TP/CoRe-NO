"""Small numerical-only rehearsals using a subset of the fit partition."""
from pathlib import Path
import torch,numpy as np
from . import stock
from ..h15 import stack,kernels
from ..h15.source import rms,norm
from .cohort import PLANS

def parts(root,name,device="cuda"):
    data={k:[]for k in ("fit","cal","dev","design")}
    for src in stock.E.ORIGINAL:
        with np.load(root/"train"/(src+".npz"))as f:
            pairs=tuple(torch.from_numpy(f[k]).to(device)for k in (name,"y"))
        for i,(k,a,b)in enumerate((("fit",0,4608),("cal",4608,5120),("dev",5120,5632),("design",5632,6144))):
            data[k].append(tuple(z[a:b]for z in pairs))
    return data

def check(root):
    from ..h15.fit import seedall
    seedall(41)
    for name in PLANS:
        data=parts(root,name)
        x,q=kernels.pooled(data["design"])
        v,a,y,u=stack.bank(name,data["fit"],data["dev"],x)
        w=stack.mix(v,y)
        r=rms((a*w[:,None]).sum(0)@u.T-q).mean()
        s=rms((v*w[:,None]).sum(0)-y).mean()
        print(name,"norm",float(rms(q).mean()),"stack",float(r),"dev",float(s),
              "candidates",rms(a-q[None]@u).mean((1,2)).view(-1).cpu().numpy().round(3),flush=True)
if __name__=="__main__":
    import sys
    check(Path(sys.argv[1]))
