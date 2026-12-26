"""H25 classical controls. Fixed geometry, three target contrasts."""
import torch
import numpy as np
from .geometry import points
from continuum25.numerical import (rms,norm,rates,dct,pooled,kernel,best,gram,ridge,nystrom,mix)
TYPES=("Ridge","Nystrom","FullAKR","DeltaAKR")


def dictionaries(name,device):
    sites=np.asarray([(x,y,t)for t in (-2,-1,0)for x,y in points(name)])
    change=rates(sites).to(device)
    identity=torch.eye(75,device=device)
    return [identity,change,identity[:,:16],identity[:,16:],
            torch.cat([identity,change],1)]


def stack(train,val,mode,m=384,chunk=8192):
    a,b=pooled(val,9216)
    u=dct().to(a.device)
    v,s=norm(a)
    points=norm(pooled(train,m)[0])[0]
    options=[]
    solutions=[]
    for matrix in dictionaries(mode,a.device):
        def view(z,matrix=matrix):
            d=z@matrix
            return d/(rms(d)+.025)*(75/d.size(1))**.5
        ref=view(points)
        for width in (.3,1.2,4.5):
            def feature(z,view=view,ref=ref,width=width):
                w=view(z)
                return torch.cat([z,w,kernel(w,ref,width),torch.ones_like(z[:,:1])],1)
            g=None
            for z,y in train:
                for k in range(0,len(z),chunk):
                    p,den=norm(z[k:k+chunk])
                    zz=torch.cat((feature(p),y[k:k+chunk]@u/den),1)
                    cross=(zz.T@zz).double()*(1.e6/len(train)/len(z))
                    g=cross if g is None else g+cross
            K=g[:-16,:-16]
            B=g[:-16,-16:]
            D=torch.eye(len(K),device=v.device,dtype=K.dtype)
            D[:len(K)-len(ref)-1]*=75.
            sol=torch.stack([torch.linalg.solve(K+w*D,B).float()for w in (.06,3.,150.,3000.)])
            options.append(feature(v)@sol)
            solutions.append((feature,sol))
    def combine(options):
        a=torch.cat(options)
        return torch.cat([a,torch.zeros_like(a[:1])],0)
    w=mix(combine(options)*s,b@u)
    def call(x):
        q,t=norm(x)
        out=combine([f(q)@coef for f,coef in solutions])
        return (out*t*w[:,None]).sum(0)@u.T
    return call



def preprocess(x):
    m=x.reshape(-1,3,25)
    d=torch.diff(m,dim=1)
    u=m-m.mean(1,True)
    rate=torch.cat([d.flatten(1),u[:,0]*.3],1)
    return rate


def fit(source,layout,name,lag):
    assert lag in range(3)and name in TYPES
    x=source[:,:75].contiguous()
    y=source[:,75+16*lag:91+16*lag].contiguous()
    if name=="DeltaAKR":x=preprocess(x)
    # Train on half of each synthetic family. Bound extreme targets
    # relative to the input scale of each reader and preserve all
    # calibration responses on the second half.
    n=len(x)//2
    t=norm(x[:n])[1]
    w=(2.*t/rms(y[:n])).clamp_max(1.)
    b=torch.cat([w*y[:n],y[n:]])
    a=[list(zip(u.chunk(6),v.chunk(6)))for u,v in zip(x.chunk(2),b.chunk(2))]
    f=(ridge,nystrom,stack,stack)[TYPES.index(name)](*a,layout)
    if name=="DeltaAKR":return lambda z:f(preprocess(z))
    return f
