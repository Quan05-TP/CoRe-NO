"""Pre-training source audit on local partitions, never on blind labels."""
from pathlib import Path
import torch,sys
from . import local,stock
from ..h15 import operator,fit
from ..h15.source import rms,norm
from ..h15.ranges import write


def one(m,x,y,seed,n=256):
    z,s=norm(x)
    r=rms(y)/s
    pilot=rms(z[:,:8]-z[:,8:16])
    ids=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))[:n]
    v=z[ids]
    d=(y/s)[ids]
    h,scale=m.encode(v)
    p=m.decode(h,scale,0)[0]
    loss=operator.objective(p,d)
    err=operator.objective(0.*p,d)
    weights=tuple(m.parameters())
    grad=torch.autograd.grad(loss,(p,h,*weights),allow_unused=True)
    size=lambda v:float(v.detach().norm())
    total=torch.sqrt(sum(g.detach().square().sum()for g in grad[2:]if g is not None))
    return dict(n=len(x),draw=n,relative=float(r.median()),observed_rate=float(pilot.median()),
                scale=float(scale.detach().median()),hold=float(err.detach()),loss=float(loss.detach()),
                slope=float((1./(.25+r)).mean()),output=size(grad[0]),state=size(grad[1]),grad=float(total))

def run(root,dest):
    out={}
    for k in stock.PLANS:
        d=local.mini(root,k,"cpu")
        result={}
        for arm in ("Flow.Joint","Arrival.Joint","Match.Joint","Flow.Free"):
            fit.seedall(18153)
            m=local.model(k,arm,d)
            values={}
            for src,(x,y)in zip(stock.ALL,d["fit"]):
                values[src]=one(m,x,y,29153)
            print(k,arm,[(key,round(v["grad"],4))for key,v in values.items()],flush=True)
            result[arm]=values
        out[k]=result
    write(dest,out)
if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
