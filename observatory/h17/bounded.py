"""Full-fold kernel comparator with bounded training influence.

The fit weights depend on training predictions' target scale only.
All test multipliers depend exclusively on the measured trace. In each
normal equation the size of the scaled response after weighting is at
most one in RMS. No clipping, rejection or tuning on held-out systems.
"""
from pathlib import Path
from ..h15 import laws,stack,kernels
from ..h15.source import norm,rms
import torch

def weighted(z,t,section):
    f=section(z).double()
    w=1./(.25+rms(t.double()))
    return f.T@(w*f),f.T@(w*t.double()),w.sum()

def candidates(name,train,val,x,m=384,chunk=12288):
    u=laws.dct().to(x.device)
    a,b=kernels.pooled(val,9216)
    v,s=norm(a)
    q,t=norm(x)
    points=norm(kernels.pooled(train,m)[0])[0]
    probes=torch.cat((v,q))
    options=[]
    for op in stack.dictionaries(name,x.device):
        def view(z):
            d=z@op
            return d/(rms(d)+.025)*(75/d.size(1))**.5
        ref=view(points)
        for width in (.3,1.2,4.5):
            def feature(z):
                w=view(z)
                return torch.cat([z,w,kernels.kernel(w,ref,width),torch.ones_like(z[:,:1])],1)
            G=B=M=0.
            for z,y in train:
                for start in range(0,len(z),chunk):
                    p,den=norm(z[start:start+chunk])
                    h=(y[start:start+chunk]@u)/den
                    g,beta,mass=weighted(p,h,feature)
                    G=G+g/len(z)
                    B=B+beta/len(z)
                    M=M+mass/len(z)
            K=1.e6*G/M
            rhs=1.e6*B/M
            D=torch.eye(len(K),device=x.device,dtype=K.dtype)
            D[:len(K)-len(ref)-1]*=75.
            solutions=torch.stack([torch.cholesky_solve(rhs,torch.linalg.cholesky(K+w*D))
                                   for w in (.06,3.,150.,3000.)])
            options.append((feature(probes).double()@solutions).float())
    opts=torch.cat(options)
    opts=torch.cat([opts,torch.zeros_like(opts[:1])],0)
    return (opts[:,:len(v)]*s,opts[:,len(v):]*t,b@u,u)

def predict(name,train,val,x):
    v,a,y,u=candidates(name,train,val,x)
    w=stack.mix(v,y)
    # Include the simple winner alongside the convex stack. Use validation only.
    choice=torch.cat([v,(v*w[:,None]).sum(0,keepdim=True)])
    decision=kernels.best(choice,y)
    if decision<len(a):p=a[decision]
    else:p=(a*w[:,None]).sum(0)
    if not torch.isfinite(p).all():raise ValueError("kernel instability")
    return p@u.T
