"""Candidate families learned from observable time order and hidden transfer.

An acoustic or thermal trajectory can be compatible with multiple latent
generators. Match the conditional laws of two-time data, then infer how
the posterior over observable changes affects the hidden endpoint.
No solver names, tags or physical parameters enter fitting or prediction
of the conditional law.
"""
import torch
import numpy as np
from ..h15 import orbit
from ..h15.source import norm,rms
from . import evidence


def coordinates(plan,device):
    q=evidence.coordinates(plan)[0].to(device)
    rate=orbit.rates(plan).to(device)
    return q,rate


def signatures(z,d):
    # The first eight sites are acquired both at t and t-1. Distinguish
    # coherent changes, localized departures and cancellation.
    a=z[:,:8]-z[:,8:16]
    b=z@d
    f=rms(a)
    g=rms(b)
    return torch.stack([g[:,0].log(),(f/g)[:,0].log(),
                         (a.abs().mean(1)/f[:,0]),(b.abs().mean(1)/g[:,0])],1)


def routes(s,n=8):
    # A median partition of a pooled, balanced population with no labels.
    if n!=8:raise ValueError("expected eight leaves")
    idx=torch.arange(len(s),device=s.device)
    out=torch.zeros(len(s),device=s.device,dtype=torch.long)
    dom=[idx]
    for k in (0,0,1):
        dom=[q for a in dom for q in a[s[a,k].argsort()].tensor_split(2)]
    for i,v in enumerate(dom):out[v]=i
    return out


def solve(j,shrink=.006):
    g=j[:,:74,:74]
    cross=j[:,:74,74:]
    W=evidence.ridge(g,shrink)
    precision=torch.linalg.inv(W)
    beta=precision@cross
    cond=j[:,74:,74:]-cross.mT@beta
    det=torch.linalg.slogdet(W).logabsdet
    return precision,det,beta,cond


def blocks(x,y,H,q):
    z,s=norm(x)
    yy=y/s
    if H is None:h=yy
    else:h=H/s
    # Radial Huber shrink prevents a quiescent exterior from supplying
    # an arbitrary scale estimate in a rare prior component.
    r=rms(yy)
    t=h/(.15+r)
    return z@q.float(),t.clamp(min=-8.,max=8.)


def covariances(u,v,ids,groups=8):
    d=u.size(1)+v.size(1)
    joint=torch.zeros(groups,d,d,dtype=torch.float64,device=u.device)
    count=torch.zeros(groups,device=u.device)
    m=torch.cat([u,v],1)
    for j in range(groups):
        rows=m[ids==j]
        if len(rows):
            joint[j]+=rows.T@rows
            count[j]+=len(rows)
    return joint,count


def sum_rows(data,plan,k,kind):
    # Quantile groups are shared by all simulation sources. All assigned
    # training examples are used, with equal total weight per source.
    first=data["fit"][0][0]
    device=first.device
    q,d=coordinates(plan,device)
    stacked=[signatures(norm(a)[0],d) for a,b in data["fit"]]
    ids=routes(torch.cat(stacked),k).split([len(x)for x in stacked])
    n0=74+16
    G=torch.zeros(k,n0,n0,dtype=torch.float64,device=device)
    count=torch.zeros(k,device=device)
    for i,((x,y),groups)in enumerate(zip(data["fit"],ids)):
        a,b=blocks(x,y,None,q)
        j,n=covariances(a,b,groups,k)
        G+=j/len(x)
        count+=n/len(x)
    pool=G.sum(0)/count.sum()
    balance=(G+.045*pool)/(count[:,None,None]+.045)
    if kind=="Pooled":balance=pool[None].expand_as(balance)
    return balance,q,d


def restrictions(j,q):
    # Recover a precision-weighted predictor from each regime. The
    # endpoint basis is unconstrained. A sign can cancel across regimes.
    P,L,B,V=solve(j)
    Prec=q@P@q.T
    off=Prec.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-5)
    gain=q@B
    cond=V.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-6).sqrt()
    return dict(projection=torch.cat((Prec,Prec/off.sqrt()[:,None],gain),2)
              .permute(1,0,2).flatten(1).float().cpu(),
                residual=cond.float().cpu(),offset=L.float().cpu())


def nominal(plan,k=8):
    return restrictions(torch.eye(90).double()[None].expand(k,-1,-1),evidence.coordinates(plan)[0])


def identify(z,projection,residual,offset):
    v=(z@projection).view(len(z),len(offset),-1)
    a,b,y=v.split((75,75,16),2)
    energy=((a*z[:,None]).sum(2)/74.).clamp_min(1.e-7)
    score=-.5*(offset+74.*energy.log())
    relative=(score-score.amax(1,keepdim=True)).clamp(min=-80.)
    # Absolute normalized energies, fitted scales and signed agreement
    # of the leave-one-out response with the original signals.
    uncertainty=rms(residual[None]*energy.sqrt()[:,:,None])
    truth=.25*rms(y)[:,:,0].log()
    cos=(b*z[:,None]).mean(2)/(rms(b)[:,:,0]+.005)
    feat=torch.cat((.075*relative,.25*energy.log(),truth,.25*uncertainty[:,:,0].log(),cos),1)
    return b,y,feat,relative
