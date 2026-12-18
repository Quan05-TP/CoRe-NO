"""Fixed 12-second CUDA training with equal center-aware objective and selection."""
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import sys
import torch
from candidate import fit,paired
from resolve import fair
from . import model


def center(z):
    return z.reshape(len(z),-1,10,10)[:,:,3:7,3:7].flatten(1)


def objective(p,y):
    err=p-y
    def rms(v):
        return (v.flatten(1).square().mean(1)+1.e-6).sqrt()
    def relative(v,t):
        return rms(v)/(rms(t).square()+.01).sqrt()
    d=err[:,1]-err[:,0]
    t=y[:,1]-y[:,0]
    return (.4*relative(center(d),center(t))+.2*relative(d,t)+
            .2*relative(center(err),center(y))+.2*relative(err,y)).mean()


def choose(initial,trained,x,y):
    with torch.no_grad():
        s=torch.stack([objective(m.eval()(x),y) for m in (initial,trained)])
        if not s.isfinite().all():
            raise ValueError("validation")
        i=int(s.argmin())
        return (initial,trained)[i],i,s.tolist()


def run(b,group,seed,engine=model):
    if group not in ("real","mixed","hybrid"):
        raise ValueError(group)
    loader=SimpleNamespace(source_data=fair.source_data if group=="real" else paired.augment,
         joint=objective,choose=choose,common=fair.common,signed=fair.signed,
         __name__="train8",__file__=__file__)
    with patch.multiple(fit,ARMS=engine.ARMS,build=engine.build,objective=objective,
                        fair=loader,ensemble=engine):
        fit.work(b/"public",b/group,seed)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
