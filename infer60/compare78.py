"""H78. Hierarchical decisions and spatial response matrices learned from exterior records."""
from types import SimpleNamespace
import torch,numpy as np
from . import compare77 as old,feature78 as fe,learn78 as nn,impulse78 as m,adapt74 as base
from .compare77 import l,p,h,bayes,baseline,RANDOM,conf
from .registry import TICKS

ANALYTIC=("LocalRidge","CoupledRidge","WideRidge","LocalUpdate","CoupledUpdate","CellMin")
NEW=nn.MODELS+ANALYTIC
ORDERS=nn.ACTIONS+("TransferCost","BestProxy","PriorOnly")
train=SimpleNamespace(MODELS=NEW,ACTIONS=ORDERS+old.train.ACTIONS)
READERS=NEW+old.READERS
ACTIONS=ORDERS+old.ACTIONS
FIXED=tuple(ACTIONS.index(z)for z in l.LAYOUTS)
assert len(READERS)==len(set(READERS))==93
assert len(ACTIONS)==len(set(ACTIONS))==62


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
                book[f"78_{r}_{t}_{name}"]=d["file"]
                records.append(dict(slot=i,clock=t,role=r,model="H78"+name,sha=d["file"],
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


def order(g,free,hist,nets):
    x,risk,_=fe.pilot(g,hist,free)
    n,t=x.shape[:2]
    y=[nets[k](x.flatten(0,1))[0].view(n,t,3).double()for k in nn.ACTIONS]
    loss=hist[1][1][...,0].clamp(0.,2.)
    y.extend([u[:,None].expand(-1,t,-1)for u in (loss.mean(-1),loss.amin(-1),loss[...,0])])
    return torch.stack(y,-1)


def buy(g,history,free,model):
    ref,nets=model
    prev,cost,profiles=old.buy(g,history,free,ref)
    risk=order(g,free,fe.setup(g,history),nets)
    return torch.cat((risk.argmin(-2).byte(),prev),-1),torch.cat((risk,cost),-1),profiles


def responses(g,j,v,hist,anchor,nets):
    public=fe.pilot(g,hist,v[...,:27])[0]
    x,u,_=fe.packet(g,hist,public,j,v,anchor)
    n,t=x.shape[:2]
    z=[nets[k](x.flatten(0,1))for k in nn.MODELS]
    fields=[q[0].double().view(n,t,16)*u for q in z]
    all_fields=x[...,fe.AFTER:].double().unflatten(-1,(fe.K,16))*u[...,None]
    a=all_fields[...,6:12,:]
    loss=hist[1][1][:,j,:,0].clamp(0.,3.)
    picked=(a*(-32.*loss).softmax(-1)[:,None,:,None]).sum(-2)
    fields.extend(a[...,1:,:].unbind(-2))
    fields.append(picked)
    return torch.stack(fields,-2),z[0][1].double().sigmoid().view(n,t,4)


def read(g,j,history,v,model,legacy):
    ref,nets=model
    prev,extra=old.read(g,j,history,v,ref,legacy)
    anchor=prev[...,old.READERS.index("H53"),:]
    hist=fe.setup(g,history)
    z,learned=responses(g,j,v,hist,anchor,nets)
    references=[prev[...,old.READERS.index(k),:]for k in conf.REFERENCES]
    win=conf.probability(g,j,old.e.s.fit(g,history),v,z[...,0,:],references)
    # Keep learned win scores against Zero and H53. The last two
    # comparators remain H75 conditional probabilities for diagnostics.
    return torch.cat((z,prev),-2),torch.cat((learned[...,:2],win[...,2:],extra),-1)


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
        assert u.shape==(*f.shape[:-2],12+9+4+3*p.K)
        assert (u[...,:4]>=0.).all()and(u[...,:4]<=1.).all()
        old.validate(dict(field=f[...,len(NEW):,:],signal=u[...,4:]),phase)
