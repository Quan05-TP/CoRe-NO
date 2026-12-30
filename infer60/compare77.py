"""Exterior replay and moving two-increment models, no new target fitting."""
from types import SimpleNamespace
import numpy as np
import torch
from . import compare76 as old,route77 as r,exterior77 as e
from .compare76 import p,h,l,weights,build,bayes,baseline,RANDOM,conf

RAW=r.METHODS+("Soft77","Hard77","Gain77","Mix77")+e.MODELS[:5]
PRIMARY="Hard77"
POLICY="Pair77"
NEW=(PRIMARY,)+tuple(x for x in RAW if x!=PRIMARY)
ORDERS=(POLICY,)+tuple(x for x in r.POLICIES if x!=POLICY)
train=SimpleNamespace(MODELS=NEW,ACTIONS=ORDERS+old.train.ACTIONS)
READERS=NEW+old.READERS
ACTIONS=ORDERS+old.ACTIONS
FIXED=tuple(ACTIONS.index(z)for z in l.LAYOUTS)
assert len(READERS)==len(set(READERS))==83
assert len(ACTIONS)==len(set(ACTIONS))==55


def order(g,x,book):
    return r.decision(g,x,book)[...,[r.POLICIES.index(k)for k in ORDERS]]


def buy(g,history,free,model):
    prev,cost,profiles=old.buy(g,history,free,model)
    book=r.history(g,history,model[0][0])
    risk=order(g,free,book)
    return (torch.cat((risk.argmin(-2).byte(),prev),-1),
            torch.cat((risk,cost),-1),profiles)


def responses(g,j,v,anchor,book):
    z=r.current(g,j,v,anchor,book)
    return r.response(j,z,book)[...,[RAW.index(k)for k in NEW],:]


def read(g,j,history,v,model,legacy):
    prev,extra=old.read(g,j,history,v,model,legacy)
    anchor=model[0][0]
    book=r.history(g,history,anchor)
    z=responses(g,j,v,anchor,book)
    references=[prev[...,old.READERS.index(k),:]for k in conf.REFERENCES]
    win=conf.probability(g,j,e.s.fit(g,history),v,z[...,0,:],references)
    return torch.cat((z,prev),-2),torch.cat((win,extra),-1)


def validate(out,phase):
    assert all(np.isfinite(t).all()for t in out.values())
    if phase=="buy":
        z=out["action"]
        assert z.dtype==np.uint8 and z.shape[-1]==len(ACTIONS)and z.max()<3
        np.testing.assert_array_equal(z[...,:len(train.ACTIONS)],out["risk"].argmin(-2))
        old.validate(dict(action=z[...,len(ORDERS):],risk=out["risk"][...,len(ORDERS):],
                          coeff=out["coeff"]),phase)
    else:
        assert phase=="read"
        f,u=out["field"],out["signal"]
        assert f.shape[-3:]==(3,len(READERS),16)and f.dtype==np.float64
        assert u.shape==(*f.shape[:-2],8+9+4+3*p.K)
        assert (u[...,:4]>=0.).all()and(u[...,:4]<=1.).all()
        old.validate(dict(field=f[...,len(NEW):,:],signal=u[...,4:]),phase)
