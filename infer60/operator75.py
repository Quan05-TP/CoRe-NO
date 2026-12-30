"""Conditional transfer from partially observed exterior increment spectra.

Average risks instead of declaring that the highest scoring law is true.
The action score uses the risk of ONE affine continuation shared by
all compatible laws. It reprices errors from using the wrong continuation.
"""
from functools import lru_cache
import torch
import numpy as np
from . import shell75 as s, layout74 as l
from .passage import difference
from . import physics74 as h

EPS=1.e-28
Q=8
Y=16
B=4


@lru_cache(None)
def anatomy(g,j,device):
    loc=s.sensor(g,j)[0]
    joint=s.shell(np.vstack((loc,l.CORE)))
    pos=np.arange(33)
    joint[:,pos,pos]+=np.asarray([z[-1]for z in s.LAWS])[:,None]
    d=np.zeros((48,49))
    d[:32,:33]=difference(33)
    d[32:,33:]=np.eye(16)-1./16.
    a=s.array(d@joint@d.T,device)
    xx=a[:,:Q,:Q]
    xy=a[:,:Q,Q:]
    operator=torch.linalg.solve(xx,xy)
    c=a[:,Q:,Q:]-xy.transpose(1,2)@operator
    return operator,c


def contract(b,score,prior,mid,old):
    # Two consecutive differences and a midpoint level are available
    # at each pilot station. A new level can have a different spectrum
    # from the increment. Temper it separately and limit each expert.
    x=score
    p=prior.mean(1,True)
    robust=prior.clamp(min=-16).mean(1,True)
    aux=(mid.clamp(min=-9.)+old.clamp(min=-9.))*.5
    def sm(x):return x.softmax(-1)
    current=sm(x)
    active=sm(.85*x+.32*robust+.45*aux)
    fit=sm(.85*x+.45*aux)
    # Avoid overweighting an old expert after seeing contradictory data.
    similarity=(fit.sqrt()*sm(p).sqrt()).sum(-1,True).clamp(0.,1.)
    adapted=active*similarity+(1.-similarity)*fit
    return {"Adaptive":adapted,"Present":current,"NoPast":fit,
            "NoTime":sm(.85*x+.32*robust),"Average":sm(.42*(x+robust)),
            "Memory":sm(p).expand_as(current),"Broad":sm(.30*x),
            "Single":torch.nn.functional.one_hot(adapted.argmax(-1),len(s.LAWS)).double()}


def infer(g,j,past,v):
    b=s.bank(g,j,v.device)
    x=b.features(v)
    z,scale=b.evidence(x)
    mid=(v[...,b.a].double()+v[...,b.b].double())*.5@b.d
    level=b.evidence(mid)[0]
    pilot=s.bank(g,-1,v.device)
    old=pilot.evidence((v[...,9:18].double()-v[...,:9].double())@pilot.d)[0]
    w=contract(b,z,past,level,old)
    return b,x,w,scale


def lossrisk(g,j,x,w,scale,parts=False):
    # Pilot-conditional second moment about the mixture mean.
    # The first 8 coordinates of the full basis equal the pilot contrasts.
    m,cov=anatomy(g,j,x.device)
    q=(x@m.permute(1,0,2).reshape(Q,-1)).unflatten(-1,(len(s.LAWS),40))
    z=q-(w[...,None]*q).sum(-2,True)
    between=z.transpose(-1,-2)@(z*w[...,None])
    within=((w*scale)@cov.flatten(1)).unflatten(-1,(40,40))
    def remainder(v):
        xy=v[...,:24,24:]
        xx=v[...,:24,:24]
        a=s.mean_diag(xx).clamp_min(EPS)[...,None,None]
        eye=torch.eye(24,dtype=v.dtype,device=x.device)
        p=torch.linalg.solve_ex(xx+eye*a*2.e-10,xy,check_errors=False)[0]
        return s.mean_diag(v[...,24:,24:]-xy.transpose(-1,-2)@p).clamp_min(0.)
    post=s.bank(g,j,x.device)
    known=(w*scale)@post.var
    shared=remainder(within+between)
    base=s.mean_diag((within+between)[...,24:,24:])
    if parts:
        pooled=remainder(within)
        assert bool(((pooled+1.e-6*base)>=known).all())
        assert bool(((shared+1.e-6*base)>=pooled).all())
        assert bool(((base+1.e-6*base)>=shared).all())
        return shared,known,base,pooled
    return shared,known,base


def policies(g,prior,pilot):
    b,x,ww,scale=infer(g,-1,prior,pilot)
    out={}
    for k in ("Adaptive","Present","NoTime","NoPast","Average"):
        result=torch.stack([torch.stack(lossrisk(g,j,x,ww[k],scale),-1)for j in range(3)],-2)
        out[k]=result[...,0]
        if k=="Adaptive":
            out["Known"]=result[...,1]
            out["Base"]=result[...,2]
    return out


def recover(g,j,prior,v):
    b,x,ww,scale=infer(g,j,prior,v)
    m=b.response(x)
    out={k:(w[...,None]*m).sum(-2)for k,w in ww.items()}
    w=ww["Adaptive"]
    u=out["Adaptive"]
    # Marginal uncertainty versus the component of posterior mean that
    # is shared by the candidate explanations.
    within=(w*scale)@b.var
    between=(w*(u[...,None,:]-m).square().mean(-1)).sum(-1)
    var=u.square().mean(-1)
    a=s.rms(u)
    strength=var/(within+between+var).clamp_min(EPS)
    trust=var/(var+between).clamp_min(EPS)
    out["Stable"]=u*trust[...,None]
    out["Sqrt"]=u*trust.sqrt()[...,None]
    out["Soft"]=u*(strength/(strength+.04))[...,None]
    mu=u
    for _ in range(6):
        resid=(m-mu[...,None,:]).square().mean(-1)
        weight=w/(within[...,None]*.001+resid+scale*b.var).clamp_min(EPS).sqrt()
        mu=(weight[...,None]*m).sum(-2)/weight.sum(-1,True)
    out["Median"]=mu
    out["Damped"]=u*.5
    out["Null"]=u*0.
    return out,torch.stack((within,between,var,strength,trust),-1)
