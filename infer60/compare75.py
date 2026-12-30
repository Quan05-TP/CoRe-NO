"""Compare analytic exterior identification against the frozen H74 panel.

All the application of the new operator below takes place without access
to current optional sensors until a purchase has been committed. No
query may use information from another query in the batch.
"""
from types import SimpleNamespace
import numpy as np
import torch
from . import compare74 as old, operator75 as op, shell75 as shell
from . import confidence75 as conf, counter75 as mc
from .compare74 import p,h,l,weights,build,bayes,baseline,RANDOM

# Prefix new labels to leave the 38 former readers and 27 former
# policies in exactly their original order. Legacy "Adaptive" is
# an unrelated manifold estimator.
NEW=("Recover","Spectrum","Present","NoPast","NoTime","Average","Memory",
     "Broad","Single","Stable","Sqrt","Soft","Median","Damped","Null")
ORDERS=("Price","Affine","Known","Reprice","Predictive","Root","Present",
        "NoTime","NoPast","Average")
train=SimpleNamespace(MODELS=NEW,ACTIONS=ORDERS+old.train.ACTIONS)
READERS=NEW+old.READERS
ACTIONS=ORDERS+old.ACTIONS
FIXED=tuple(ACTIONS.index(z)for z in l.LAYOUTS)
assert len(READERS)==len(set(READERS))==53
assert len(ACTIONS)==len(set(ACTIONS))==37


def score(g,prior,pilot):
    rules=op.policies(g,prior,pilot)
    a=rules["Adaptive"]
    b=rules["Known"]
    # Gap uses public sensor coordinates only. The rule is smooth and
    # has not seen the length scale or the identity of either system.
    price=b+(a-b)/(1.+(8./g)**8)
    return price,rules


def order(g,prior,pilot):
    price,rules=score(g,prior,pilot)
    known,ambiguity,within,root=mc.plans(g,prior,pilot)
    torch.testing.assert_close(known,rules["Known"])
    return torch.stack((price,rules["Adaptive"],known,known+ambiguity,
           within+ambiguity,root,*[rules[k]for k in ORDERS[6:]]),-1)


def buy(g,history,free,model):
    prev,cost,profiles=old.buy(g,history,free,model)
    risk=order(g,shell.fit(g,history),free)
    return (torch.cat((risk.argmin(-2).byte(),prev),-1),
            torch.cat((risk,cost),-1),profiles)


def continuation(g,j,prior,v):
    out,signal=op.recover(g,j,prior,v)
    power=1./(1.+(8./g)**4)
    result=power*out["Adaptive"]+(1.-power)*out["Broad"]
    out.update(Recover=result,Spectrum=out["Adaptive"])
    return shell.center(torch.stack([out[k]for k in NEW],-2)),signal


def read(g,j,history,v,model,legacy):
    prev,extras=old.read(g,j,history,v,model)
    prior=shell.fit(g,history)
    contrast,signal=continuation(g,j,prior,v)
    anchor=prev[...,old.READERS.index("H53"),:]
    dc=anchor.mean(-1,True)
    complete=torch.cat((contrast+dc[...,None],prev,legacy.double()),-2)
    references=[complete[...,READERS.index(k),:]for k in conf.REFERENCES]
    win=conf.probability(g,j,prior,v,contrast[...,0,:],references)
    return complete,torch.cat([win,signal,extras],-1)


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
        assert u.shape==(*f.shape[:-2],9+4+3*p.K)
        assert (u[...,:9]>=0.).all()and(u[...,:4]<=1.).all()and(u[...,7:9]<=1.+1.e-10).all()
        old.validate(dict(field=f[...,len(NEW):,:],signal=u[...,9:]),phase)
        dc=f[...,READERS.index("H53"),:].mean(-1,keepdims=True)
        np.testing.assert_allclose(f[...,:len(NEW),:].mean(-1),
                    np.broadcast_to(dc,(*dc.shape[:-1],len(NEW))),rtol=1.e-10,atol=1.e-12)
