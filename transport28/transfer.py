"""Expanded screening on the old H20 special cases."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from . import units
from response26 import pilot as B, stress as S, retrospective as R

HASH="1a15975c2100c52b50de139a8e5eb8130b27adf5d6ecf2f6a28eeee5d14a73fc"
I,H=R.I,R.H


def others(mode,path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH
    geo=json.loads((Path(__file__).resolve().parents[1]/"observatory/h22/geometry.json").read_bytes())
    loc={tuple(p):i for i,p in enumerate(geo["grid"])}
    j=[loc[tuple(x)]for x in I.sites()[I.arrays()[mode]]]
    assert len(set(j))==75
    with np.load(path,allow_pickle=False)as z:
        return {k:(z[k][:,j].copy(),z[k][:,-16:].copy())
                for k in ("pressure","maze","ocean","heating")}


def measure(mode,clock,path,extra):
    base=R.evaluate(mode,clock,path)
    records=others(mode,extra)
    dev={k:(torch.as_tensor(x,device="cuda"),torch.as_tensor(t,device="cuda"))
         for k,(x,t) in records.items()}
    @torch.no_grad()
    def evaluate(net,past,internal):
        result=base(net,past,internal)
        net.eval()
        for k,(x,t) in dev.items():
            p=net(x)[0][:,net.core]/40.
            assert torch.isfinite(p).all()
            result[k]=float(B.P.reduce(p,t))
            result[k+"_magnitude"]=float(B.P.rmse(p,0.).mean()/B.P.rmse(t,0.).mean())
            if hasattr(net,"support"):
                for name,val in net.support(x).items():
                    result[k+"_"+name]=float(val.mean())
        net.train()
        return result
    return evaluate


def screen(stress,archive,history,previous,path,arms,builder,layouts=H.MODES,**kw):
    extra=Path("../work/h20/historical.npz")
    clock=S.data(stress)
    for mode in layouts:
        B.inspect=measure(mode,clock,previous,extra)
        try:
            B.screen(archive,history,path,arms,layouts=(mode,),builder=builder,**kw)
        finally:
            B.inspect=S.original
