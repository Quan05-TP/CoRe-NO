"""Transport units fitted from observed rates, with and without gradient equalization.

An average of per-family univariate losses is a training objective. The
inference kernel never receives an index of the simulator used to train it.
"""
import torch
from torch import nn
from ..h15.source import norm,rms
from ..h15 import operator
from ..h18 import losses


def health(x,y):
    z,s=norm(x)
    d=rms(y)/s
    return d/(.25+d)


def precondition(model,rows,method):
    factors=[]
    for x,y in rows:
        w=health(x,y)
        if method=="Scale":
            factors.append(w.mean().clamp_min(.015).pow(-.75))
        elif method in ("Tangent","Strong"):
            # One identical deterministic subset per family to estimate
            # the strength at the common initialization. Timed before
            # training and under the same cap.
            g=torch.Generator(device=x.device).manual_seed(29153)
            r=torch.randperm(len(x),generator=g,device=x.device)[:384]
            z,s=norm(x[r])
            loss=operator.objective(model(z),y[r]/s)
            params=tuple(p for p in model.parameters()if p.requires_grad)
            grad=torch.autograd.grad(loss,params,allow_unused=True)
            n=torch.stack([t.square().sum()for t in grad if t is not None]).sum().sqrt()
            factors.append(n.clamp_min(1.e-5).pow(-.5 if method=="Tangent"else -1.))
        else:raise KeyError(method)
    v=torch.stack(factors)
    a=(v/v.median()).clamp(.14,5.)
    a=a/a.mean()
    if not bool(torch.isfinite(a).all()):raise ValueError("gradient estimate")
    return a

def attach(rows,weights):
    out=[]
    for (x,y),w in zip(rows,weights):
        scale=norm(x)[1]
        out.append((x,torch.cat([y,scale*w],1)))
    return out


def objective(model,z,y,n,links):
    pred,f=losses.fields(model,z,n)
    w=y[:,-1:]
    target=y[:,:16]
    risk=(w*rms(pred-target)/(.25+rms(target))).mean()
    if n:
        h=y[-n:,16:516].view(n,5,100)
        x=f.reshape(n,5,100)
        for p,q,k in ((x,h,.24),(x[:,2:]-x[:,1:-1],h[:,2:]-h[:,1:-1],.06)):
            risk=risk+k*(w[-n:,None]*rms(p-q)/(.25+rms(q))).mean()
        if links:
            q=y[-links:,-2:]
            m=losses.physical_pair(q[:,0],x[-links:])
            v=losses.physical_pair(q[:,0],h[-links:])
            obs=m[1::2,1:4]-m[::2,2:]
            truth=v[1::2,1:4]-v[::2,2:]
            scale=.25+.5*(rms(v[1::2,1:4])+rms(v[::2,2:]))
            risk=risk+.375*(w[-links::2,None]*rms(obs-truth)/scale).mean()
    return risk
