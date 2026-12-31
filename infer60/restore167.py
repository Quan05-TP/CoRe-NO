"""H167. Compare coherent and power-only inversion at identical inferred symbols."""
import numpy as np,torch
from . import state164 as m
from .design80 import ctr,rms,dot

VAR=("coherent","forecast","power","no_level","wrong_age","coherent_raw","phase_random","zero_time")
BIAS=("hold","fit","current","pilot","level","used","change_share","spread","retained","argmax","band",
      "vx","vy","decay","age","unit","conditional","proof","plausible","stable")
SMALL=1.e-26


def positions(q,g):
    i,j=m.f.n.keys(g,q.device)[-2:]
    packet=m.f.packet(q,g)
    mid=.5*(q[:,:,i].double()+q[:,:,j].double())
    return i,j,mid,packet


def sym(x):return .5*(x+x.transpose(-2,-1))


def posterior(B,resid,obs_count):
    v=B@B.transpose(-2,-1)
    obs=v[...,:obs_count,:obs_count]
    xy=v[...,obs_count:,:obs_count]
    I=torch.eye(obs_count,device=B.device,dtype=B.dtype)
    L=torch.linalg.cholesky(sym(obs)+I)
    update=(xy@torch.cholesky_solve(resid[...,None],L))[...,0]
    cond=v[...,obs_count:,obs_count:]-xy@torch.cholesky_solve(xy.transpose(-2,-1),L)
    variance=cond.diagonal(dim1=-1,dim2=-2).clamp_min(0.).mean(-1)
    return update,variance


def solve(h,q,g,band,reg,period=128,mode="regular",compressed=False):
    if compressed:
        from . import short170
        geo=short170.geometry(g,band,h.device,period)
        clock=tuple(range(11,19))
    else:
        geo=m.geometry(g,band,h.device,period)
        clock=m.CLOCK
    order,H,t,Q,dt,k,F,front=geo
    init=m.start(h,g)
    if mode=="cold":init=init*0.
    hold=m.fit(h,geo,init,False,12,reg)
    fit=m.fit(h,geo,hold["rate"],True,4,reg)
    pred,d=m.project(h,q,g,geo,hold,fit,init,band,clock)
    i,j,mid,packet=positions(q,g)
    z=fit["z"]
    amp=fit["amp"]
    ref=fit["unit"]
    # Factor from t-2 to midpoint, last change, pilot change and target.
    step=torch.exp(z)
    a=Q[j]*(.5*step*(step+1.))[:,:,None]
    b=Q[j]*(step*(step-1.))[:,:,None]
    lag=Q[j[:9]]*(step-1.)[:,:,None]
    y=Q[75:]*(step*(step-1.))[:,:,None]
    def remove_mean(v):return v-v.mean(-2,True)
    features=torch.cat((remove_mean(a),b,lag,remove_mean(y)),2)
    signal=d[...,17]
    observed=torch.cat((ctr(mid),packet),-1)
    duration=d[...,6]-2.
    # Leave global time alignment to the 66 most recent observations.
    T=torch.exp(duration[...,None]*z[:,None])
    c=T*amp[:,None]
    initial=(features[:,None]@c[...,None]).real[...,0]
    X=m.f.atom(T[...,None,:]*features[:,None])
    delta=observed[:,:,None]-initial[...,:75]
    # 'Power' discards phase and estimates it entirely at query time.
    # This uses the symbols and attenuated empirical amplitude of each law.
    power=amp.abs()
    power=.85*power+.15*power.square().mean(-1,True).sqrt()
    power=power[:,None]*T.abs()
    C=m.f.atom(features[:,None]*power[...,None,:])
    def normalized(C,y):
        sig=rms(C[...,33:75,:].flatten(-2))*np.sqrt(C.size(-1))
        bound=rms(C[...,:33,:].flatten(-2))*np.sqrt(C.size(-1))
        noise=(d[...,0]+.55*d[...,1]).clamp(.0003,.33)
        a=(bound*noise+.00008*ref[:,None,None]).clamp_min(SMALL)
        b=(sig*noise+1.e-6*ref[:,None,None]).clamp_min(SMALL)
        n=torch.cat((a[...,None].expand(*a.shape,33),b[...,None].expand(*b.shape,42)),-1)
        U=torch.cat((C[...,:75,:]/n[...,None],C[...,75:,:]),-2)
        return posterior(U,y/n,75)[0]
    power_only=normalized(C,observed[:,:,None])
    # Conditional mean under the same initial ridge and additive noise as
    # in the history. The level contrasts remove the global intercept.
    roots=fit["X"][:,None]
    projected=torch.linalg.solve_triangular(roots,X.transpose(-2,-1),upper=False).transpose(-2,-1)
    adjust,var=posterior(projected,delta,75)
    short=posterior(projected[...,33:,:],delta[...,33:],42)[0]
    raw=initial[...,75:]
    coherent=raw+adjust
    wrong=(features[:,None,:,75:]@(amp[:,None]*torch.exp((clock[0]+clock[-1]-4.-duration[...,None])*z[:,None]))[...,None]).real[...,0]
    noage=(features[:,:,75:]@amp[...,None]).real[...,0][:,None].expand_as(raw)
    vals=torch.stack((coherent,pred,power_only,raw+short,wrong,raw,(features[:,None,:,75:]@(c.abs()*torch.exp(1j*torch.arange(len(k),device=k.device,dtype=k.dtype)*2.399963))[...,None]).real[...,0],noage),3)
    vals=ctr(vals)
    ratio=rms(vals)/signal[...,None].clamp_min(SMALL)
    clip=(6./ratio.clamp_min(6.)).clamp_max(1.)
    d=torch.cat((d,(var.sqrt()*ref[:,None,None]/signal.clamp_min(SMALL)).clamp_max(1.e5)[...,None]),-1)
    return vals*clip[...,None],d


def build(h,q,g,bands=m.BANDS,reg=1.e-7,period=128,mode="regular",compressed=False):
    rows=[]
    for b in bands:
        size=4 if b<=5 else 3 if b<=7 else 2
        pieces=[solve(x,u,g,b,reg,period,mode,compressed)for x,u in zip(h.split(size),q.split(size))]
        rows.append(tuple(map(torch.cat,zip(*pieces))))
    v,t=[torch.cat(a,2)for a in zip(*rows)]
    assert v.shape[:2]==q.shape[:2] and v.shape[-2:]==(len(VAR),16)and t.shape[-1]==20
    assert v.isfinite().all()and t.isfinite().all()
    return v,t


def weigh(v,d):
    cost=d[...,14]
    w=(-5.*cost).softmax(-1)
    stats=(w[...,None]*d).sum(2)
    x=ctr((w[...,None,None]*v).sum(2))
    y=x[:,:,0]
    scale=rms(y)+.08*stats[...,17]
    spread=(w*rms(v[:,:,:,0]-y[:,:,None])).sum(-1)/scale.clamp_min(SMALL)
    fit,held,now,lag,level,sharp=stats[...,:6].unbind(-1)
    # The held-window relative error here is in units of field amplitude.
    # Current and lag errors use the much smaller measured change unit.
    score=fit/.003+held/.012+now/.30+lag/.40+level/.45+spread/.60
    loose=(1.+score.pow(4)).reciprocal()
    base=m.recover(v[:,:,:,1],d[...,:19],torch.zeros_like(y))[2]
    data=(held/.04+now/.2+lag/.24)
    strong=(1.+data.pow(4)).reciprocal()
    keep=cost<=cost.amin(-1,True)+.7
    obs_rel=(fit+.15*held)*stats[...,18]/stats[...,17].clamp_min(SMALL)
    noise=(.28*now+.22*lag+.35*obs_rel.clamp_max(1.))*(rms(y)+.025*stats[...,17])
    diag=torch.stack((held,fit,now,lag,level,loose,stats[...,16],spread,keep.double().sum(2),
                w.amax(2),stats[...,12],stats[...,7],stats[...,8],stats[...,9],stats[...,6],
                stats[...,17],stats[...,19],noise,base,strong),-1)
    return x,diag,w,keep
