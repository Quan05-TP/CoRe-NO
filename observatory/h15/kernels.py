"""Classical baselines sharing the source trajectories and 75 readings.

Exact centered kernel solvers on a balanced support subset, plus a full-data
Nyström fit with multiple bandwidths and a local nearest-neighbor estimator.
All choices use numerical validation only. No target response calibration.
"""
from __future__ import annotations
import time,json,sys
from pathlib import Path
import torch,numpy as np
from . import trace,pack,panels,orbit,mixture,laws
from .source import norm,rms
from observatory.h13 import regression

def features(x,plan):
    d=orbit.rates(plan[:,:3]).numpy()
    a=x[:,:8]-x[:,8:16]
    return (x,x[:,:16],x[:,16:],x@d,np.column_stack([x[:,:8],a]))

def pooled(groups,n=None):
    size=min(map(lambda t: len(t[0]),groups))
    if n is not None:size=min(size,n//len(groups))
    pts=[]
    for x,y in groups:
        idx=torch.linspace(0,len(y)-1,size,device=x.device).round().long()
        pts.append((x[idx],y[idx]))
    return tuple(torch.cat(a)for a in zip(*pts))

def exact(name,train,val,x,limit=1152):
    plan=pack.layout(name)
    a,b=pooled(train,limit)
    c,d=pooled(val,1536)
    z,s=norm(a)
    w,t=norm(c)
    q,u=norm(x)
    to=lambda x:x.double().cpu().numpy()
    y=to(b/s)
    truth=to(d/t)
    source,valid,query=[features(to(t),plan)for t in (z,w,q)]
    out={}
    for arm in regression.ARMS:
        f,risk=regression._fit(arm,source,y,valid,truth)
        out["Support"+arm]=torch.as_tensor(f(query),device=x.device,dtype=x.dtype)*u
    return out

def scalar_gaussian(plan):
    pos=plan[plan[:,3]==0,:3]
    q=pack.plans.CENTER
    dest=np.vstack([np.column_stack([q,np.full(16,t)]) for t in (1,2)])
    du=pos[:,None,:]-np.vstack([pos,dest])
    maps=[]
    for l in (.65,1.25,2.5,4.,6.5):
        for c in (.25,.5,1.,3.):
            k=np.exp(-.5*((du/[l,l,l/c])**2).sum(-1))
            for s in (.001,.1):
                r=np.linalg.inv(k[:,:len(pos)]+s*np.eye(len(pos)))
                a=r.sum(-1,keepdims=True)
                maps.append((r-a@a.T/a.sum())@(k[:,-16:]-k[:,-32:-16]))
    return np.stack(maps)

def kernel(x,anchors,gamma):
    d=x.square().sum(1,keepdim=True)+anchors.square().sum(1)[None]-2*x@anchors.T
    return torch.exp((-gamma/150.)*d.clamp_min(0.))

def best(pred,truth):
    err=rms(pred-truth[None]).mean((1,2))
    return int(err.argmin())

def gram(inputs):
    # Full fold, with equal total weight for each solver.
    t=None
    for x,y in inputs:
        z,s=norm(x)
        q=torch.cat([z,y/s],1)
        g=q.double().T@q.double()/len(x)
        t=g if t is None else t+g
    return t/len(inputs)

def ridge(train,val,x):
    g=gram(train)
    a,b=pooled(val,8192)
    v,s=norm(a)
    q,t=norm(x)
    maps=[]
    for reg in (.00001,.0001,.001,.01,.1,1.,10.):
        eye=torch.eye(75,device=x.device,dtype=g.dtype)
        maps.append(torch.linalg.solve(g[:75,:75]+reg*eye,g[:75,75:]).float())
    w=torch.stack(maps)
    idx=best((v@w)*s,b)
    return q@w[idx]*t

def nystrom(train,val,x,landmarks=768,chunk=4096):
    a,b=pooled(val,8192)
    v,s=norm(a)
    q,t=norm(x)
    anchors=norm(pooled(train,landmarks)[0])[0]
    specs=[]
    answers=[]
    for r in (.16,.55,1.6,4.):
        weight=kernel(anchors,anchors,r).double()
        ev,V=torch.linalg.eigh((weight+weight.T)*.5)
        m=(V/ev.clamp_min(.0001).sqrt()).float()
        g=None
        def feature(x):
            return torch.cat([x,kernel(x,anchors,r)@m,torch.ones_like(x[:,:1])],1)
        for u,y in train:
            for i in range(0,len(u),chunk):
                z,h=norm(u[i:i+chunk])
                X=torch.cat([feature(z),y[i:i+chunk]/h],1)
                p=(X.T@X).double()*((1.e6/len(train))/len(u))
                g=p if g is None else g+p
        K=g[:-16,:-16]
        B=g[:-16,-16:]
        eye=torch.eye(K.size(0),device=x.device,dtype=K.dtype)
        scale=torch.ones_like(eye.diagonal())
        scale[:75]=75.
        eye=eye*scale
        w=torch.stack([torch.linalg.solve(K+e*eye,B).float()for e in (.01,.1,1.,10.,100.,1000.)])
        pred=feature(v)@w*s
        specs.append(pred)
        answers.append(feature(q)@w*t)
    idx=best(torch.cat(specs),b)
    return torch.cat(answers)[idx]

def manifold(train,val,x):
    # Correlation neighbors permit sign reversal. Query features are the
    # same 75 normalized scalars as every other fit. Retain all trajectories.
    members=[]
    for u,y in train:
        z,s=norm(u)
        members.append((z,y/s))
    a,b=pooled(val,1536)
    v,s=norm(a)
    q,t=norm(x)
    z=torch.cat([v,q])
    outputs=[]
    for h in z.split(64):
        q0,idx=None,None
        for u,y in members:
            for p in range(0,len(u),65536):
                c=h@u[p:p+65536].T
                values,j=c.abs().topk(min(128,c.shape[1]),1)
                y0=c.gather(1,j).sign()[:,:,None]*y[p+j]
                if q0 is None:q0,idx=values,y0
                else:
                    q0,j=torch.cat([q0,values],1).topk(128,1)
                    idx=torch.cat([idx,y0],1).gather(1,j[:,:,None].expand(-1,-1,16))
        res=[]
        for k in (8,32,128):
            for beta in (0.,.2,1.):
                m=(q0[:,:k]*beta).softmax(1)
                res.append((m[:,:,None]*idx[:,:k]).sum(1))
        outputs.append(torch.stack(res,0))
    pred=torch.cat(outputs,1)
    scale=x.new_tensor([.25,.5,1.])
    pred=(pred[:,None]*scale[None,:,None,None]).flatten(0,1)
    i=best(pred[:,:len(v)]*s,b)
    return pred[i,len(v):]*t

def adaptive(train,val,x,name,components=48):
    from .operator import fit_library
    lib=fit_library(train,pack.layout(name)[:,:3],components,12,4122)
    a,b=pooled(val,8192)
    def maps(x):
        z,s=norm(x)
        mu,q,lo,_=laws.posterior(z,lib)
        out=[]
        for temp in (.5,1.,2.,4.):
            w=(lo/temp).softmax(-1)
            y=(mu*w[:,:,None]).sum(1)
            u=(w[:,:,None]*(mu-y[:,None]).square()).sum(1).mean(-1,keepdim=True)
            var=(y*y).mean(-1,keepdim=True).clamp_min(1.e-12)
            for damp in (0.,.2,1.):
                out.append(y*s*var/(var+damp*u))
        return torch.stack(out)
    i=best(maps(a),b)
    return maps(x)[i]

def predict(name,data,x,arms):
    plan=pack.layout(name)
    z,s=norm(x)
    out={}
    train=data["fit"]
    val=data["dev"]
    main=plan[:,3]==0
    a,b=pooled(val,8192)
    v,t=norm(a)
    for m in arms:
        if m=="Hold":out[m]=torch.zeros_like(x[:,:16])
        elif m in ("Trace","TraceJ0"):
            p=trace.predict(z.cpu().numpy(),name,stable=m=="TraceJ0")
            out[m]=torch.as_tensor(p,dtype=x.dtype,device=x.device)*s
        elif m=="GP":
            g=torch.as_tensor(scalar_gaussian(plan),device=x.device,dtype=x.dtype)
            idx=best((v[:,main]@g)*t,b)
            out[m]=z[:,main]@g[idx]*s
        elif m=="Support":out.update(exact(name,train,val,x))
        elif m=="Ridge":out[m]=ridge(train,val,x)
        elif m=="Nystrom":out[m]=nystrom(train,val,x)
        elif m=="Neighbors":out[m]=manifold(train,val,x)
        elif m=="Adaptive":out[m]=adaptive(train,val,x,name)
        elif m=="FullAKR":
            from . import stack
            out[m]=stack.predict(name,train,val,x)
        else:raise ValueError(m)
    return out
