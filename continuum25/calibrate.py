"""Calibrate a frozen reader with independent source simulations alone.

The support check measures departure from the source distribution.
All statistics and matrices are computed on source rows. A query
influences neither its own rule nor another query.
"""
import torch
import numpy as np
from . import intake as I
from . import handoff as H


def choice(x):
    return x[:,:16].double().mean(1)>.244


def rms(x):
    return x.square().mean(-1).clamp_min(0.).sqrt()


def core(pred):
    return pred.reshape(-1,4,4,10)[:,-1,:,3:7].reshape(-1,16)


def skill_event(pred,y):
    e=(y-pred).square()
    s=y.square()
    def loss(v):
        q=v.reshape(-1,2,2,2,2).sum((2,4)).flatten(1)
        return torch.cat([v.sum(1,keepdim=True),q],1)
    return (loss(e)<loss(s)).double()


def pairs(mode):
    g=I.sites()[I.arrays()[mode]]
    a,b=np.triu_indices(len(g),1)
    distance=np.abs(g[a]-g[b])
    space=distance[:,:2].sum(1)
    time=distance[:,2]
    ans=[np.stack([a[u],b[u]],1)for u in (np.logical_and(space==0,time>0),
        *[np.logical_and(space==0,time==t)for t in np.unique(time[space==0])],
        *[np.logical_and(time==0,space==t)for t in (1,2,3,4)],
        np.logical_and(time==0,space>=10))]
    return [q for q in ans if len(q)]


def observed(x,mode):
    # Avoid evaluating a repeated-site change via a low-precision GEMM.
    x=x.double()
    m=x.mean(1)
    mu=x[:,:16].mean(1)
    h=x-m[:,None]
    sd=rms(h).clamp_min(1.e-6)
    fast=rms(x[:,:8]-x[:,8:16]).clamp_min(1.e-6)
    stats=[m,mu,sd.log(),fast.log(),(fast/sd).log()]
    for j,pair in enumerate(pairs(mode)):
        left,right=torch.as_tensor(pair,device=x.device).T
        u=h[:,left]
        v=h[:,right]
        a=rms(u-v)
        corr=(u*v).mean(1)/(rms(u)*rms(v)).clamp_min(1.e-12)
        if j==0:
            innovation=a.clamp_min(1.e-6)
        stats.extend((a.clamp_min(1.e-6).log(),corr))
    return torch.stack(stats,1),innovation


def normalize(x,stats=None):
    if stats is None:
        stats=(x.mean(0),x.std(0,unbiased=False).clamp_min(1.e-6))
    return (x-stats[0])/stats[1],stats


def support(x):
    z,stats=normalize(x)
    w=torch.linalg.inv(z.T@z/len(z)+.15*torch.eye(z.size(1),device=x.device,dtype=x.dtype))
    d=((z@w)*z).sum(1)
    cutoff=torch.quantile(d,.99).clamp_min(1.e-8)
    return stats,w,cutoff


def distance(x,trained):
    stats,w,cutoff=trained
    v=normalize(x,stats)[0]
    ratio=((v@w)*v).sum(1).clamp_min(0.)/cutoff
    return ratio,ratio.clamp_min(1.).pow(-2)


def scale(p,y):
    a=p.new_tensor(1.)
    u,v=(p*y).mean(1),(p*p).mean(1)
    eps=(rms(y).mean()*.025).square()+1.e-20
    for i in range(10):
        w=((p*a-y).square().mean(1)+eps).rsqrt()
        a=((u*w).sum()/(v*w).sum().clamp_min(1.e-18)).clamp(0.,1.5)
    return a


def diagnose(x,mode):
    v,s=observed(x,mode)
    return v,s,choice(x)


def adjust(p,aux,features,t):
    v,s=features
    law,amp,bound=t
    radius,trust=distance(v,law)
    size=rms(p).clamp_min(1.e-12)
    factor=torch.minimum(amp,bound*s/size)*trust
    a=p*factor[:,None]
    x=torch.cat((v,aux[:,:6].double(),torch.stack((
        radius.log1p(),trust,size.log(),factor,(size/s).log(),rms(a).clamp_min(1.e-12).log()),1)),1)
    return a,x,factor,radius,trust


def logistic(x,y):
    # Independent damped Newton solves, normalized loss per case.
    z,stats=normalize(x)
    u=torch.cat((torch.ones_like(z[:,:1]),z.clamp(-4.,4.)),1)
    w=u.new_zeros(y.size(1),u.size(1))
    reg=u.new_full((u.size(1),),.018)
    reg[0]=1.e-5
    eye=torch.diag(reg)
    for _ in range(11):
        p=torch.sigmoid(u@w.T)
        grad=(p-y).T@u/len(u)+w*reg
        h=(p*(1.-p)).T
        H=(u.T@(u[None]*h[:,:,None]))/len(u)+eye
        step=torch.linalg.solve(H,grad[:,:,None]).squeeze(-1)
        w=w-step.clamp(-2.,2.)
    return stats,w


def success(features,model):
    stats,w=model
    z=normalize(features,stats)[0].clamp(-4.,4.)
    return (z@w[:,1:].T+w[:,0]).sigmoid()


def fit(info,p,aux,y):
    v,b,tags=info
    result=[]
    for k in (False,True):
        j=tags==k
        a=p[j].double()
        t=y[j].double()
        s=b[j]
        if len(t)<64:
            raise ValueError("missing source bin")
        model=(support(v[j]),scale(a,t),torch.quantile(rms(t)/s,.995))
        pred,z,*_=adjust(a,aux[j],(v[j],s),model)
        good=skill_event(pred,t)
        result.append((model,logistic(z,good),good.mean(0)))
    return result


def apply(info,p,aux,model):
    v,b,tags=info
    d=p.new_zeros((len(p),13),dtype=torch.float64)
    for k in (0,1):
        j=tags==bool(k)
        if not j.any():
            continue
        law,clf,rate=model[k]
        pred,z,a,rad,trust=adjust(p[j].double(),aux[j],(v[j],b[j]),law)
        d[j]=torch.cat([torch.stack([a,rad,trust],1),success(z,clf),rate.expand(len(z),-1)],1)
    if not torch.isfinite(d).all():
        raise ArithmeticError("invalid calibration")
    return d


def check():
    torch.set_num_threads(1)
    torch.manual_seed(31415)
    for m in H.MODES:
        x=torch.randn(896,75)*.06
        x[::2]+=.5
        y=torch.randn(896,16)*.03
        raw=y*.44+torch.randn_like(y)*.028
        aux=torch.randn(896,6)
        law=fit(diagnose(x,m),raw,aux,y)
        a=apply(diagnose(x,m),raw,aux,law)
        order=torch.arange(24,-1,-1)
        for i in (order,order[0:1],order[-2:-1]):
            b=apply(diagnose(x[i],m),raw[i],aux[i],law)
            torch.testing.assert_close(b,a[i],rtol=1.e-10,atol=1.e-11)
        assert np.array_equal(choice(x).numpy(),H.choice(x.numpy()[:,:16]))
        assert (a[:,:3]>=0).all()and (a[:,0]<=1.5).all()
        assert (a[:,3:]<=1.).all()and(a[:,3:]>=0.).all()
        assert not skill_event(torch.zeros_like(y),y).any()
        v=apply(diagnose(torch.full_like(x,.5),m),raw,aux,law)
        assert (v[:,0]*rms(raw)<1.e-5).all()
        print(m,"passed",a.mean(0)[:3].tolist())


if __name__=="__main__":
    check()
