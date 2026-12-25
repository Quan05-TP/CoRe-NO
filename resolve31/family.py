"""Simulation-conditioned subspaces with contrasting spatial resolutions.

Use the block covariance of internal changes and the observed
spacetime histories. A posterior over candidate generators is inferred
from the *measured block alone*. The conditional mean uses the cross
block. Only training simulations are grouped. Test trajectories are
never pooled or labeled. A second prior over the observed time-scale
relaxes the assumption that one clock is shared across systems.
"""
import math
import torch
from . import covariance as V, atlas
from escape30.laws import rms,cosine,bound

# Complete simulation counts in the memory, decision fit, and calibration.
LOCAL=(192,192,192,256,256,256,256,1536,512,1024)
FULL=(1024,1024,1024,256,256,256,256,1024,1024,512,512,512,192)


def signals(x,grid):
    # 72 measurements support exact horizontal reflection. Split into
    # 20 time averages and 52 right-directed temporal differences.
    v=x[:,:72].double()
    v=v-v.mean(1,keepdim=True)
    _,__,ix,_,idx,_=grid
    d=v.index_select(1,ix[0])-v.index_select(1,ix[1])
    traces=v.index_select(1,idx.flatten()).view(-1,16,4).mean(-1)
    other=.5*(v[:,4:8]+v[:,12:16])
    profile=torch.cat((traces,other),1)
    profile=profile-profile.mean(1,keepdim=True)
    r=rms(d)
    s=rms(profile)
    lograte=(r/s).clamp(1.e-6,7.).log()
    return profile/s,d/r,lograte,r


def build(x,y,sizes,labels=None):
    grid=V.geometry(x.device)
    ix,flip,*_=grid
    assert len(x)==4*sum(sizes)
    if labels is None:
        group=torch.arange(len(sizes),device=x.device).repeat_interleave(
             torch.tensor(sizes,device=x.device)).repeat_interleave(4)
    else:group=labels
    profile,dt,lograte,r=signals(torch.cat([x[:,:72],x[:,ix]]),grid)
    response=bound(torch.cat((y,y[:,flip])).double()/r,lograte.new_tensor(6.))
    w=torch.cat([group,group])
    z=torch.cat([profile,dt,response],1)
    size=len(sizes)
    cov=[]
    theta=[]
    ids=[]
    for a in range(size):
        h=w==a
        rate=lograte[h].flatten()
        hi=torch.quantile(rate,.5)
        fast=h&(lograte.flatten()>hi)
        # Fixed equal priors per generator irrespective of sample count.
        for key in (fast,h&~fast):
            value=z[key]
            if len(value)<40:value=z[h];key=h
            q=lograte[key]
            cov.append(value.T@value/len(value))
            theta.append(torch.stack([q.mean(),q.std().clamp_min(.28),q.new_tensor(len(value))]))
            ids.append(a)
    return grid,torch.stack(cov),torch.stack(theta),torch.tensor(ids,device=x.device)


def factor(bank,amount=.08,variant="paired"):
    grid,g,t,idx=bank
    if variant=="changes":g=g[:,20:,20:]
    p=g.size(-1)-16
    b=g[:,:p,:p]
    target=g[:,p:,p:]
    link=g[:,:p,p:]
    # Coherence in directions whose energy is below the sample scale
    # is attenuated rather than inferred by inverting zero variance.
    q=amount*(1.+96./t[:,2:])
    S=b+torch.eye(p,device=g.device)[None]*q[:,None]
    L=torch.linalg.cholesky(S)
    inv=torch.cholesky_inverse(L)
    route=inv@link
    G=route.transpose(1,2)@link
    logdet=L.diagonal(dim1=1,dim2=2).log().sum(1)*2.
    tr=lambda v:v.diagonal(dim1=1,dim2=2).sum(1)
    reach=tr(G)/tr(target).clamp_min(1.e-20)
    basis=grid[-1]
    B=lambda v:(basis@v@basis.T).diagonal(dim1=1,dim2=2)
    f=(B(G)/B(target).clamp_min(1.e-18)).clamp(0.,1.)
    return inv.flatten(0,1).T,route.transpose(1,2).flatten(0,1).T,logdet,reach,f


def predict(x,bank,layers,clock=1.,temperature=.28,floor=.0):
    grid,_,stats,ids=bank
    profile,d,s,r=signals(x,grid)
    def route(layer):
        inv,link,det,reach,f=layer
        v=d if inv.size(0)==52 else torch.cat([profile,d],1)
        p=v.size(1)
        q=((v@inv).view(len(x),-1,p)*v[:,None]).sum(2)
        cost=.5*(p*(q/p).clamp_min(1.e-16).log()+det)
        z=(v@link).view(len(x),-1,16)
        return cost,z,reach,f
    a,d1,r1,e1=route(layers[0])
    b,d2,r2,e2=route(layers[1])
    l=stats[:,0]
    var=stats[:,1]
    term=.5*((s-l)/var).square()+var.log()
    dist=.56*a+.44*b
    w=(-temperature*dist-clock*term).softmax(1)
    pred=lambda z:(w[:,None]@z)[:,0]
    support=(w.square().sum(1,keepdim=True))
    q=.5*(d1+d2)
    p=pred(q)
    reach=w@(.5*(r1+r2))[:,None]
    frac=.5*(e1+e2)
    a=q@grid[-1].T
    proj=pred(a*(frac.clamp_min(1.e-7).sqrt()+floor)/(1.+floor))@grid[-1]
    spread=(w*q.square().mean(2)).sum(1,keepdim=True).clamp_min(1.e-25)
    length=rms(p)
    quality=torch.cat([support,reach,length.square()/spread,length,
        cosine(pred(d1),pred(d2)),rms(pred(d1)-pred(d2)),rms(proj),
        (w*dist).sum(1,keepdim=True)/60.,(w*term).sum(1,keepdim=True)],1)
    return torch.cat([p*r,pred(d1)*r,pred(d2)*r,proj*r,quality,w],1)


def collect(x,bank,batch=768,amount=.08,**opts):
    layers=[factor(bank,amount,k)for k in ("paired","changes")]
    return torch.cat([predict(a,bank,layers,**opts)for a in x.split(batch)])
