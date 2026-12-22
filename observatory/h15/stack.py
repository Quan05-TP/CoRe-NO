"""Full-training-fold adaptive kernel regression with independent stacking.

Use multiple feature views, frequencies and bandwidths, tuning the stack
on a balanced source validation subset without pseudo-labels from test.
Exact support KRR/AKR remain as separate baselines.
"""
import torch
from . import laws,orbit,pack,kernels
from .source import norm,rms

def dictionaries(name,device):
    change=orbit.rates(pack.layout(name)[:,:3]).to(device)
    identity=torch.eye(75,device=device)
    return [identity,change,identity[:,:16],identity[:,16:],
            torch.cat([identity,change],1)]

def bank(name,train,val,x,m=384,chunk=8192):
    u=laws.dct().to(x.device)
    a,b=kernels.pooled(val,9216)
    v,s=norm(a)
    q,t=norm(x)
    points=norm(kernels.pooled(train,m)[0])[0]
    probes=torch.cat((v,q))
    options=[]
    for j,map in enumerate(dictionaries(name,x.device)):
        def view(z):
            d=z@map
            return d/(rms(d)+.025)*(75/d.size(1))**.5
        ref=view(points)
        for width in (.3,1.2,4.5):
            def feature(z):
                w=view(z)
                return torch.cat([z,w,kernels.kernel(w,ref,width),torch.ones_like(z[:,:1])],1)
            g=None
            for z,y in train:
                for k in range(0,len(z),chunk):
                    p,den=norm(z[k:k+chunk])
                    zz=torch.cat((feature(p),y[k:k+chunk]@u/den),1)
                    cross=(zz.T@zz).double()*(1.e6/len(train)/len(z))
                    g=cross if g is None else g+cross
            K=g[:-16,:-16]
            B=g[:-16,-16:]
            D=torch.eye(len(K),device=x.device,dtype=K.dtype)
            D[:len(K)-len(ref)-1]*=75.
            sol=torch.stack([torch.linalg.solve(K+w*D,B).float()for w in (.06,3.,150.,3000.)])
            options.append(feature(probes)@sol)
    opts=torch.cat(options)
    opts=torch.cat([opts,torch.zeros_like(opts[:1])],0)
    return (opts[:,:len(v)]*s,opts[:,len(v):]*t,b@u,u)

def mix(choices,y):
    # Convex combination by DCT frequency and by global error. Mirror
    # descent with a small entropy penalty, smoothed RMSE objective.
    base=choices-y
    n,k,d=base.shape
    w=base.new_full((n,d),1/n)
    scale=rms(y).mean()
    for i in range(220):
        diff=(w[:,None]*base).sum(0)
        grad=(base*(diff/(rms(diff)+.01*scale))).mean(1)/scale
        grad=.5*grad+.5*grad.mean(1,keepdim=True)
        w=(.996*w.clamp_min(1.e-16).log()-grad*6.).softmax(0)
    return w

def predict(name,train,val,x):
    v,a,y,u=bank(name,train,val,x)
    w=mix(v,y)
    return (a*w[:,None]).sum(0)@u.T
