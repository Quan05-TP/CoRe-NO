"""One inference interface per reader. No collective normalization."""
import numpy as np
import torch
from torch import nn
from . import (practice as P, channels as C, reference as B, evolution as E,
               transit as T, orbit as O, secant as S, rates as R, lift as H)


class Input(nn.Module):
    def __init__(self,net,prepare):
        super().__init__()
        self.net=net
        self.prepare=prepare

    @property
    def core(self):
        return self.net.core

    def forward(self,x):
        return self.net(self.prepare(x))


def unwrapped(loss):
    def obj(p,y,q,model):
        return loss(p,y,q,model.net)
    return obj


def create(mode,arm,data=None):
    # Restoring an existing model initializes buffers of the required
    # shapes only. These are overwritten by strict state_dict loading.
    def before(f,n=75,count=1,modeflag=False):
        if data is None:
            return torch.zeros((n,n)if count==1 else (count,n,n))
        return f(data,mode)if modeflag else f(data)
    name,kind=arm.split(".")
    if name=="Reference"and kind in B.NAMES:
        w=before(S.metric,75,2)
        return B.Baseline(kind,mode,w),B.objective
    if name=="Evolution"and kind in E.ARMS:
        w=before(E.whitener)
        if kind in ("Readout","Smooth"):
            m=(C.Direct if kind=="Readout"else C.Transfer)(kind,d=512,width=80)
            m.trunk[0]=nn.Linear(240,512)
            m.register_buffer("white",w)
            m.trunk=nn.Sequential(E.Inputs(w),m.trunk)
        else:
            m=E.PathNet(kind,w)
        return Input(m,E.prepare),unwrapped(E.loss)
    if name=="Transit"and kind in T.ARMS:
        w=before(T.whiten)
        return Input(T.Reader(kind,w),T.prepare),unwrapped(T.loss)
    if name=="Orbit"and kind in O.ARMS:
        w=before(O.design,84,modeflag=True)
        return O.Atlas(kind,mode,w),O.loss
    if name=="Secant"and kind in S.ARMS:
        w=before(S.metric,75,2)
        return S.Chart(kind,mode,w),S.loss
    if name=="Rate"and kind in R.NAMES:
        w=before(lambda v:R.learn(v,mode,kind),75,3)
        return R.Transport(kind,mode,w),R.loss
    if name=="Lift"and kind in H.NAMES:
        w=before(H.calibrate,84,2,True)
        return H.Lift(kind,mode,w),H.loss
    raise ValueError(arm)


def check(mode,names):
    torch.manual_seed(39551)
    rows=[torch.randn(12,4,235)*.022 for _ in range(3)]
    rows[2][:,:,:75]+=.5
    v=torch.cat(rows).flatten(0,1)
    x,y=v[:,:75],40.*v[:,75:]
    for arm in names:
        model,f=create(mode,arm,rows)
        p,q=model(x)
        value=f(p,y,q,model)
        value.backward()
        assert torch.isfinite(value)and p.shape==y.shape
        assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in model.parameters())
        state=model.state_dict()
        replay,_=create(mode,arm)
        replay.load_state_dict(state,strict=True)
        with torch.no_grad():
            for idx in (slice(None),slice(0,1)):
                a,b=replay(x[idx])
                torch.testing.assert_close(p[idx],a,atol=2.e-5,rtol=2.e-5)
                torch.testing.assert_close(q[idx,:6],b[:,:6],atol=2.e-5,rtol=2.e-5)
        print(mode,arm,sum(v.numel()for v in state.values()),float(value))


if __name__=="__main__":
    torch.set_num_threads(1)
    for mode in P.I.MODES[:2]:
        check(mode,["Reference."+k for k in B.NAMES]+["Evolution.Readout","Evolution.Cascade",
              "Evolution.Direct","Transit.Transit","Transit.Direct","Orbit.Orbit","Secant.Secant",
              "Rate.Rate","Rate.Packet","Lift.Lift","Lift.Free","Lift.Offset"])
