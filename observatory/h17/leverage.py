"""Controlled stress on a small source-only split, no target outcomes."""
from pathlib import Path
import json,sys
import torch,numpy as np
from . import sandbox,bounded,stock
from ..h15 import fit,kernels,stack
from ..h15.source import norm,rms

def test(root):
    name="Thermal1Now"
    fit.seedall(0)
    data=sandbox.parts(root,name)
    rows=data["fit"]
    pos=stock.E.ORIGINAL.index("reflect")
    a,b=rows[pos]
    with np.load(root/"train"/"tail.npz")as f:
        ids=f["ids"][-1:]
        x,y=[torch.tensor(f[k][-1:],device=a.device)for k in (name,"y")]
    if torch.equal(a[-1],x[0]):raise ValueError("overlap")
    query,truth=kernels.pooled(data["design"])
    def loss(p):return float(rms(p-truth).mean())
    d=dict(size=sum(len(t)for t,v in rows),index=int(ids[0]),hold=loss(0.),
           scale=float(norm(x)[1]),ratio=float(rms(y)/norm(x)[1]))
    for mod in [stack,bounded]:
        base=mod.predict(name,rows,data["dev"],query)
        pairs=rows.copy()
        pairs[pos]=torch.cat([a[:-1],x]),torch.cat([b[:-1],y])
        shift=mod.predict(name,pairs,data["dev"],query)
        d[mod.__name__]=dict(original=loss(base),replaced=loss(shift),
                              drift=float(rms(shift-base).mean()))
    return d

if __name__=="__main__":
    result=test(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n")
