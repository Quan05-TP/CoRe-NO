"""H76. One packet per query. H74 and H75 are immutable controls."""
from types import SimpleNamespace
import numpy as np
import torch
from . import compare75 as old, feature76 as fe, bridge76 as a, learn76 as nn, band76
from .compare75 import p,h,l,bayes,baseline,RANDOM,conf
from .registry import TICKS

NEW=("BlendHalf","Stratum","SoftBand","FastBand","SafeBand","Revisit","Measured","Ambient","Offset","Discount","PastGain")+nn.MODELS
ORDERS=("GlobalLaw","Resolve","Exterior","LocalLaw","Optimistic","Midpoint","EnvelopeRisk")+nn.ACTIONS
train=SimpleNamespace(MODELS=NEW,ACTIONS=ORDERS+old.train.ACTIONS)
READERS=NEW+old.READERS
ACTIONS=ORDERS+old.ACTIONS
FIXED=tuple(ACTIONS.index(z)for z in l.LAYOUTS)
assert len(READERS)==len(set(READERS))==68
assert len(ACTIONS)==len(set(ACTIONS))==48


def weights(home,i):
    book,records=old.weights(home,i)
    for r,names in enumerate((nn.MODELS,nn.ACTIONS)):
        draws=set()
        for t in TICKS:
            sets=set()
            for name in names:
                d,f=nn.verify(home,i,t,r,name)
                s=d["stats"]
                draws.add(s["draw"])
                sets.add(d["train"])
                book[f"76_{r}_{t}_{name}"]=d["file"]
                records.append(dict(slot=i,clock=t,role=r,model="H76"+name,sha=d["file"],
                        train=d["train"],draw=s["draw"],steps=s["used"][t][0],
                        time=s["used"][t][1],total=s["seconds"],
                        parameters=s["parameters"],memory=s["peak_bytes"]))
            assert len(sets)==1
        assert len(draws)==1
        assert draws=={x["draw"]for x in records if x["role"]==r}
    return book,records


def build(home,i,t,role):
    ref=old.build(home,i,t,role)
    r=int(role=="buy")
    return ref,{k:nn.get(home,i,t,r,k)[0]for k in (nn.MODELS,nn.ACTIONS)[r]}


def arbitrate(hist,u):
    # Interpolate using the disagreement of model-conditional error
    # bounds. Use measured losses where these bounds are least informative.
    combo,replay,low,high,mid=u.unbind(-1)
    gap=(high-low).clamp(0.,1.)
    noise=hist[1][:,None,:,:3,6].mean(-1)
    # Model weight increases with variation across proxy regions.
    alpha=(.025+.35*noise)/(.055+.35*noise+gap)
    price=torch.lerp(replay.clamp(.0,2.),low,alpha)
    conservative=torch.maximum(replay.clamp(.0,2.),low)
    return torch.stack((high,price,combo,replay,low,mid,conservative),-1)


def order(g,hist,free,nets):
    inputs,risk,scale=fe.pilot(g,hist,free)
    n,t=inputs.shape[:2]
    scores=[nets[k](inputs.flatten(0,1))[0].double().view(n,t,3)for k in nn.ACTIONS]
    return torch.cat((arbitrate(hist,risk),torch.stack(scores,-1)),-1)


def buy(g,history,free,model):
    ref,nets=model
    prev,cost,profiles=old.buy(g,history,free,ref)
    risk=order(g,a.summarize(g,history),free,nets)
    return (torch.cat((risk.argmin(-2).byte(),prev),-1),
            torch.cat((risk,cost),-1),profiles)


def assemble(hist,j,raw,base,y):
    measured=raw[...,2,:]
    ambient=raw[...,0,:]
    offset=raw[...,3,:]
    dc=measured.mean(-1,True)
    gain=hist[1][:,None,j,2,7:8].clamp(.0,1.)
    pull=(hist[1][:,None,j,2,0:1]-1.).clamp_min(0.)
    empirical=gain*a.ctr(measured)+dc
    discount=(1.-(1.-gain)*(.15+pull*5.).clamp_max(1.))
    # Keep a share of the frozen H53 mean when offset-free interpolation
    # has little advantage over the free-offset model in past replays.
    z=hist[1][:,None,j]
    advantage=(z[...,0,4:5]-z[...,2,4:5])
    weight=(.25-3.*advantage).clamp(.0,.75)
    adj=torch.lerp(dc,base.mean(-1,True),weight)
    att=discount*(.75*a.ctr(measured)+.25*a.ctr(ambient))
    pred=att+adj
    alt=discount*a.ctr(measured)+dc
    mix=.5*measured+.5*y[0]
    return torch.stack((pred,measured,ambient,offset,alt,empirical,mix,*y),-2)


def lift(g,j,hist,v,anchor,nets):
    public=fe.pilot(g,hist,v[...,:27])[0]
    q,unit,raw=fe.packet(g,hist,public,j,v,anchor)
    y=[nets[k](q.flatten(0,1))[0].double().reshape(*q.shape[:-1],16)*unit for k in nn.MODELS]
    return assemble(hist,j,raw,anchor,y)


def recover(g,j,history,hist,v,base,nets,anchor):
    y=lift(g,j,hist,v,base,nets)
    band=band76.project(g,j,history,anchor,a.features(g,hist,j,v)[0],base,y[...,7,:])
    return torch.cat((y[...,6:7,:],band,y[...,:6,:],y[...,7:,:]),-2)


def read(g,j,history,v,model,legacy):
    ref,nets=model
    prev,extra=old.read(g,j,history,v,ref,legacy)
    anchor=prev[...,old.READERS.index("H53"),:]
    z=recover(g,j,history,a.summarize(g,history),v,anchor,nets,ref[0])
    references=[prev[...,old.READERS.index(k),:]for k in conf.REFERENCES]
    win=conf.probability(g,j,old.shell.fit(g,history),v,z[...,0,:],references)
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
        assert u.shape==(*f.shape[:-2],4+9+4+3*p.K)
        assert (u[...,:4]>=0.).all()and(u[...,:4]<=1.).all()
        old.validate(dict(field=f[...,len(NEW):,:],signal=u[...,4:]),phase)
