"""Test changes of measuring convention on exposed development panels."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from response26 import observer as V, retrospective as R, pilot as B, stress as S
from continuum25 import pathwise as D
H,I = R.H,R.I
# x -> a x + b,  y -> a y
CHANGES = (("plus",1.,.5),("minus",1.,-.5),("small",.1,0.),("large",10.,0.),
           ("shift",1.,.1),("contrast",-1.,1.),("scale",.1,.21))


def measure(mode,clock,path):
    base = R.evaluate(mode,clock,path)
    x,y = R.onetime(path)
    z = torch.as_tensor(x[:,H.MODES.index(mode)].copy(),device="cuda")
    t = torch.as_tensor(y.copy(),device="cuda")*40.
    @torch.no_grad()
    def evaluate(net,past,dev):
        net.eval()
        result = base(net,past,dev)
        net.eval()
        outcomes = {}
        for key,a,b in (("plain",1.,0.),*CHANGES):
            p = torch.cat([net(v)[0]for v in (a*z+b).split(512)])/a
            p = p[:,net.core]
            q = t[:,net.core]
            outcomes[key] = p
            for panel,sl in R.SLICES.items():
                result[panel+"_"+key] = float(B.P.reduce(p[sl],q[sl]))
                result[panel+"_drift_"+key] = float(
                    B.P.rmse(p[sl],outcomes["plain"][sl]).mean()/B.P.rmse(q[sl],0.).mean())
            assert torch.isfinite(p).all()
        net.train()
        return result
    return evaluate


def screen(stress,archive,history,previous,path,arms,builder,layouts=H.MODES,**opts):
    clock = S.data(stress)
    for mode in layouts:
        S.B.inspect = measure(mode,clock,previous)
        try:
            S.B.screen(archive,history,path,arms,layouts=(mode,),builder=builder,**opts)
        finally:
            S.B.inspect = S.original
