"""Prediction, uncertainty and cost from one episode of exterior data.
H53-backed reference routes are retained. No additional source fitting.
"""
from types import SimpleNamespace
import numpy as np,torch
from . import compare78 as old,cov79 as m,route77 as r,exterior77 as e
from .compare78 import l,p,h,bayes,baseline,RANDOM,conf,weights,build

NEW=("Oriented","Round79","Single79","History79","Pure79","Flat79","NoField79")
ORDERS=("Forecast79","RoundCost","SingleCost","HistoricCost","Price79","Replay79")
train=SimpleNamespace(MODELS=NEW,ACTIONS=ORDERS+old.train.ACTIONS)
READERS=NEW+old.READERS
ACTIONS=ORDERS+old.ACTIONS
FIXED=tuple(ACTIONS.index(z)for z in l.LAYOUTS)
assert len(READERS)==len(set(READERS))==100
assert len(ACTIONS)==len(set(ACTIONS))==68


def history(g,history,anchor):
    # Destination support and four cross-fitted blocks.
    bank=m.bank(g,history.device)
    prior=bank.support(history)
    without=((prior.sum(1,True)-prior)/3.).repeat_interleave(5,dim=1)
    x,y,hist,z,full=e.setup(g,history,anchor)
    ref=r.stats(x,y,hist,z,full)
    base=full[:,:,:,[5,6,8,11,12],:]
    signed=torch.stack([bank.predict(j,x[:,:,j],without)for j in range(3)],2)
    objective=e.ctr(y)[:,:,None,None]
    options=torch.cat((signed[...,None,:],
             e.ctr(base).unsqueeze(3).expand(-1,-1,-1,4,-1,-1)),4)
    loss=e.rms(objective.unsqueeze(3)-options)
    denom=e.rms(e.ctr(y)).sum(1).clamp_min(m.EPS)
    costs=loss.sum(1)/denom[:,None,None,None]
    hold=loss.unflatten(1,(4,5)).sum(2)
    part=e.rms(e.ctr(y)).unflatten(1,(4,5)).sum(-1)
    excluded=(loss.sum(1,True)-hold)/(denom[:,None]-part).clamp_min(m.EPS)[:,:,None,None,None]
    wt=gate(excluded).repeat_interleave(5,1)
    yhat=(options*wt[...,None]).sum(-2)
    risk=e.rms(yhat-objective).sum(1)/denom[:,None,None]
    return bank,prior.mean(1,True),costs,risk,(hist,z,ref)


def gate(cost):
    # Two groups. Separate protection for a directional kernel when it
    # would otherwise get diluted by its own isotropic special cases.
    bias=cost.new_tensor((1.,0.,0.,0.,0.,0.))
    return (-32.*(cost+.06).log()+bias).softmax(-1)


def prices(g,free,book):
    bank,prior,costs,risk,ext=book
    q=bank.risk(free,prior)
    past=risk.transpose(1,2)[:,None]
    score=(past+.025)*q.pow(.45)
    return torch.cat((score,q[...,:1,:],past[...,:1,:].expand_as(q[...,:1,:])),-2).transpose(-1,-2)


def extract(g,j,v,anchor,book):
    bank,prior,costs,risk,ext=book
    z=r.current(g,j,v,anchor,ext)
    base=z[...,[5,6,8,11,12],:]
    # Aggregate DC risk separately using all old measures, including H53.
    level=(z.mean(-1)*(-40.*(ext[2][1][:,None,j]+.05).log()).softmax(-1)).sum(-1,True)
    candidates=bank.predict(j,v,prior)
    options=torch.cat((candidates[...,None,:],
                 e.ctr(base).unsqueeze(2).expand(-1,-1,4,-1,-1)),3)
    w=gate(costs[:,None,j])
    voted=(w[...,None]*options).sum(-2)
    flat=(options[:,:,0].mean(-2))
    clipped=gate(costs[:,None,j,0].clone().index_fill(-1,
                   torch.tensor([0],device=v.device),torch.inf))
    no=(clipped[...,None]*options[:,:,0]).sum(-2)
    return torch.cat((voted,torch.stack((candidates[...,0,:],flat,no),-2)),-2)+level[...,None]


def buy(g,history0,free,model):
    ref,cost,extra=old.buy(g,history0,free,model)
    book=history(g,history0,model[0][0][0])
    risk=prices(g,free,book)
    return torch.cat((risk.argmin(-2).byte(),ref),-1),torch.cat((risk,cost),-1),extra


def read(g,j,history0,v,model,legacy):
    prev,extra=old.read(g,j,history0,v,model,legacy)
    anchor=model[0][0][0]
    book=history(g,history0,anchor)
    y=extract(g,j,v,anchor,book)
    ref=[prev[...,old.READERS.index(k),:]for k in conf.REFERENCES]
    win=conf.probability(g,j,e.s.fit(g,history0),v,y[...,0,:],ref)
    return torch.cat((y,prev),-2),torch.cat((win,extra),-1)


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
        assert u.shape==(*f.shape[:-2],16+9+4+3*p.K)
        assert (u[...,:4]>=0.).all()and(u[...,:4]<=1.).all()
        old.validate(dict(field=f[...,len(NEW):,:],signal=u[...,4:]),phase)
