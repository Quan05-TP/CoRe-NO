"""Read only history + pilot when buying, one disjoint packet when reading."""
from functools import lru_cache
import numpy as np
import torch
from reach53 import aperture_linear as al
from reach53.horizon_forecast import LINEAR,references
from . import path74 as p,physics74 as h,layout74 as l,decision74 as train,book70 as b
from .registry import ar,table,SLOTS,TICKS

HEUR=("Direction","Consistency","LeaveOne","Guard","CrossFit","AxisRisk")
LINEAR_POLICIES=tuple(v+s for v in ("Spectral","Transport","Static","All","Low","High")
                    for s in ("Fraction","Energy"))
ACTIONS=train.ACTIONS+HEUR+LINEAR_POLICIES+l.LAYOUTS
RAW=("H53","SpatialFit","WaveFit","WaveResidual","LineFit","SignedLine",
    "Quarter","Half","Full","OnePair","Regression","Aligned","Shared","Replace","LeaveOne","Guard")
READERS=train.MODELS+RAW+LINEAR
FIXED=tuple(ACTIONS.index(z)for z in l.LAYOUTS)
RANDOM=("Uniform","Matched","WithinHole")
assert len(ACTIONS)==len(set(ACTIONS))==27
assert len(READERS)==len(set(READERS))==38


def weights(home,i):
    book={}
    records=[]
    for r,names in enumerate((train.MODELS,train.ACTIONS)):
        draw=set()
        for t in TICKS:
            sets=set()
            for name in names:
                d,f=train.verify(home,i,t,r,name)
                s=d["stats"]
                draw.add(s["draw"])
                sets.add(d["train"])
                book[f"{r}_{t}_{name}"]=d["file"]
                records.append(dict(slot=i,clock=t,role=r,model=name,sha=d["file"],train=d["train"],
                    draw=s["draw"],steps=s["used"][t][0],time=s["used"][t][1],
                    total=s["seconds"],parameters=s["parameters"],memory=s["peak_bytes"]))
            assert len(sets)==1
        assert len(draw)==1
    book["H53"]=b.replay.old.match68.verify(home,i,"SelfScale")["file"]
    return book,records


def build(home,i,t,role):
    anchor=b.replay.old_model(home,i,"SelfScale",t,"cuda")
    opts=train.ACTIONS if role=="buy" else train.MODELS
    return anchor,{k:train.get(home,i,t,int(role=="buy"),k)[0]for k in opts}


@lru_cache(None)
def rules(g):
    v=l.array(g)
    law=al.law(v[0,:27])
    return law,[al.law(a)for a in v]


def bayes(free,g):
    z=free.reshape(-1,27)
    inp=b.replay.units(z)[0]
    choice=al.decide(inp,*rules(g))
    assert tuple(choice)==LINEAR_POLICIES
    return np.stack(list(choice.values()),1).astype("B").reshape(*free.shape[:2],-1)


def baseline(v,g,j):
    z=v.reshape(-1,75)
    x,u=b.replay.units(z)
    raw=references(x,l.array(g)[j])
    ref=np.stack(list(raw.values()),1).astype("f")*u[:,None]
    return ref.reshape(*v.shape[:2],len(LINEAR),16)


def profiles(x,y):
    # A simple mandatory comparator, frozen at the original clipped
    # coefficient. No in-sample oracle used for final evaluation.
    z=h.ctr(y.double())
    den=z.square().mean(-1).sqrt().sum(1)
    v=z.new_zeros(len(z),3,10)
    v[:,0,5]=h.rms(z).mean(1)
    for j in (1,2):
        t,r,s,bias=h.scatter(x[:,:,j],j)
        u=h.shape(t,j)
        energy=s.sum(-1).clamp_min(h.EPS)
        step=((u*z).mean(-1).sum(-1)/energy).clamp(0,1)
        beta=(r.sum(-1)/energy).clamp(0,1)
        mean=.5*(step+beta)
        v[:,j,5]=h.rms(z-u*mean[:,None,None]).mean(1)
        v[:,j,7:]=torch.stack((step,beta,mean),-1)
    return v


def risks(inputs):
    z=inputs[...,train.A:train.A+p.K*7].double().sinh().unflatten(-1,(7,p.K))
    avg=z[...,0,:]
    worst=z[...,2,:]
    return avg,avg+.35*(worst-avg)


def buy(g,history,free,model):
    anchor,nets=model
    x,y=l.gather(history,g)
    public=torch.stack([p.encode(g,j,x[:,:,j],y,free,None,anchor)for j in range(3)],2)
    n,t=public.shape[:2]
    scores=[nets[k](public.flatten(0,1))[0].double().reshape(n,t,3)for k in train.ACTIONS]
    z=profiles(x,y)
    rank=h.coherence(x)
    direct=1+z[:,1:,-1].argmax(-1)
    agree=1+rank[:,:,0].argmax(-1)
    expected,worst=risks(public)
    def spread(v):return v[:,None].expand(n,t)
    decisions=[a.argmin(-1)for a in scores]
    decisions.extend((spread(direct),spread(agree),expected.amin(-1).argmin(-1),
         worst.amin(-1).argmin(-1),expected[...,0].argmin(-1),spread(z[:,:,5].argmin(-1))))
    # Geometry-only Bayesian policies and fixed placements are identical
    # across training seeds. They are computed outside the GPU kernel.
    return torch.stack(decisions,-1).byte(),torch.stack(scores,-1),z


def read(g,j,history,v,model):
    anchor,nets=model
    x,y=l.gather(history,g)
    n,t=v.shape[:2]
    before,row,u,dc,base=p.encode(g,j,x[:,:,j],y,v[...,:27],v,anchor)
    z=profiles(x,y)
    fields=[]
    signals=[]
    for k in train.MODELS:
        yhat,logit,_,_,coef=nets[k](row.flatten(0,1))
        result=h.ctr(yhat.view(n,t,16).double())*u
        fields.append(result+dc)
        if k==train.MODELS[0]:
            signals=[logit.sigmoid().double().view(n,t,4),coef.flatten(1).double().view(n,t,-1)]
    bank=row[...,p.AFTER:].view(n,t,p.K,16).double()*u[...,None]
    v0=h.basis(v,g,j,anchor)[0]
    extras=h.proposals(z,j,v,g,anchor)[0]
    fields.append(v0[...,0,:]+dc)
    fields.extend(bank[...,k,:]+dc for k in (3,4,5,6,7))
    fields.extend(extras[...,k,:]+dc for k in range(3,len(h.MODES)))
    for risk in risks(before):
        pick=risk.argmin(-1)
        least=bank.gather(2,pick[...,None,None].expand(-1,-1,1,16)).squeeze(2)
        fields.append(least+dc)
    assert len(fields)==len(train.MODELS)+len(RAW)
    return torch.stack(fields,-2),torch.cat(signals,-1)


def validate(d,phase):
    assert all(np.isfinite(t).all()for t in d.values())
    if phase=="buy":
        v=d["action"]
        assert v.dtype==np.uint8 and v.max()<3 and v.shape[-1]==len(ACTIONS)
        assert (v[...,FIXED]==np.arange(3)).all()
        np.testing.assert_array_equal(v[...,:len(train.ACTIONS)],d["risk"].argmin(-2))
        np.testing.assert_array_equal(v[...,ACTIONS.index("Direction")],
                          np.broadcast_to(1+d["coeff"][:,None,1:,-1].argmax(-1),v.shape[:-1]))
    else:
        assert phase=="read"
        fields=d["field"]
        assert fields.shape[-3:]==(3,len(READERS),16) and fields.dtype==np.float64
        assert (fields[...,READERS.index("Zero"),:]==0.).all()
        signals=d["signal"]
        assert signals.shape==(*fields.shape[:-2],4+p.K*3)
        assert (np.abs(signals[...,4:]).reshape(-1,p.K).sum(-1)<1.65001).all()
