"""Add real multi-rate integration to a development check, never to training."""
from pathlib import Path
import json,torch
import numpy as np
from . import pilot as B
I=B.I
TAG="6bac3e733f50813939b84880c20cfd8e36ccb03fb6c4d8d39cc325525e403b47"
original=B.inspect


def data(file):
    with np.load(file,allow_pickle=False)as f:
        v=f["rows"]
        assert I.tag(v)==TAG and v.shape==(6,192,973)
    return v


def evaluate(mode,v):
    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x),device="cuda")
    a=tensor(v[:,:,I.arrays()[mode]])
    b=tensor(v[:,:,-160:][:,:,I.CORE])
    def clock(net,past,dev):
        record=original(net,past,dev)
        net.eval()
        with torch.no_grad():
            z=torch.cat([net(r)[0].index_select(1,net.core)/40.
                         for r in a.flatten(0,1).split(384)]).view_as(b)
            for k,(p,y) in enumerate(zip(z,b)):
                record["speed"+str(k)]=float(B.P.reduce(p,y))
                record["size"+str(k)]=float(p.square().mean().sqrt()/y.square().mean().sqrt())
                record["cos"+str(k)]=float((p*y).mean()/(p.square().mean()*y.square().mean()).clamp_min(1.e-34).sqrt())
            assert np.isfinite(list(record.values())).all()
        net.train()
        return record
    return clock


def screen(stress,archive,history,path,arms,layouts=B.T.MODES,**kw):
    v=data(stress)
    for mode in layouts:
        B.inspect=evaluate(mode,v)
        try:
            B.screen(archive,history,path,arms,layouts=(mode,),**kw)
        finally:
            B.inspect=original
