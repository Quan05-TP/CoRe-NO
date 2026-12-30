"""Episode-specific matrix from exterior input perturbations to 16 interior contrasts.

Never fit on a current occurrence of the missing region. The prior is
applied to held-out exterior examples. Fit the discrepancy, not just a
gain on the prior. Cross-score by excluding each corner's five responses.
"""
import torch,numpy as np
from . import layout74 as l,bridge76 as b,shell75 as s

EPS=1.e-22
ctr,rms=b.ctr,b.rms
K=6


def encode(g,j,v):
    _,i,u=s.sensor(g,j)
    now,prev=v[...,i].double(),v[...,u].double()
    d=now-prev
    t=v[...,9:18].double()-v[...,:9].double()
    def sphere(q):
        z=ctr(q)
        scale=rms(z).clamp_min(EPS)
        return z/scale[...,None]/np.sqrt(z.shape[-1]),scale
    a,m=sphere(d)
    b,_=sphere(t)
    c,_=sphere((now+prev)*.5)
    # A joint phase code distinguishes a moving wave from a spatial
    # snapshot. Its norm is at most one even for a flat window.
    return torch.cat((a,b,c),-1),m


def prior(g,j,x):
    law=s.bank(g,j,x.device)
    q=law.features(x)
    z=law.evidence(q)[0]
    return ((.54*z).softmax(-1)[...,None]*law.response(q)).sum(-2)


def bases(u):
    a,b,c=u.split((33,9,33),-1)
    joint=torch.cat((a*.8,b*.48,c*.36),-1)
    return a,joint


def maps(hx,out):
    # A single dual factorization per metric and ridge. Reusing the
    # inverse diagonal blocks yields exact leave-one-corner predictions.
    n,m=hx.shape[:2]
    eye=torch.eye(m,device=hx.device,dtype=hx.dtype)
    pairs=bases(hx)
    grams=torch.stack([z@z.transpose(1,2)for z in pairs],1)
    ridge=hx.new_tensor((.06,.45))[None,:,None,None]
    mat=grams[:,:,None]+eye*ridge[:,None]
    inv=torch.linalg.inv(mat)
    beta=inv@out[:,None,None]
    corners=inv.unflatten(-2,(4,5)).unflatten(-1,(4,5))
    blocks=corners.diagonal(dim1=-4,dim2=-2).movedim(-1,-3)
    loo=torch.linalg.solve(blocks,beta.unflatten(-2,(4,5))).flatten(-3,-2)
    return pairs,beta,inv,(out[:,None,None]-loo)


def setup(g,h):
    packets,y=l.gather(h,g)
    patches=[]
    obs=[]
    for j in range(3):
        x=packets[:,:,j]
        a,m=encode(g,j,x)
        f=prior(g,j,x)
        unit=m[...,None].clamp_min(m.mean(1)[:,None,None]*.005+EPS)
        target=ctr(y)/unit
        fields=torch.cat((target,target-f/unit),-1)
        pairs,beta,inv,hold=maps(a,fields)
        pred=assemble(hold.permute(0,3,1,2,4),unit,f)
        label=ctr(y)[:,:,None]
        diff=rms(pred-label)
        den=rms(label).sum(1).clamp_min(EPS)
        scores=diff.sum(1)/den
        size=rms(pred).sum(1)/den
        cos=(pred*label).sum((1,3))/(pred.square().sum((1,3))*label.square().sum((1,3))).sqrt().clamp_min(EPS)
        per=diff.unflatten(1,(4,5)).sum(2)/rms(label).unflatten(1,(4,5)).sum(2).clamp_min(EPS)
        stress=per.clamp_max(4.).std(1,unbiased=False)
        detail=torch.stack((scores,size,cos,stress),-1)
        patches.append((pairs,beta,inv))
        obs.append(detail)
    return patches,torch.stack(obs,1)


def assemble(z,unit,f):
    # (metric, ridge) indexed fits, all under an identical design.
    raw,res=(z*unit[...,None,None,:]).split(16,-1)
    def limit(x):
        bound=rms(x).clamp_min(EPS)
        return x*(unit.squeeze(-1)*1.4/bound).clamp_max(1.)[...,None]
    return torch.stack((f,limit(raw[...,0,0,:]),limit(raw[...,1,0,:]),limit(raw[...,1,1,:]),
              f+limit(res[...,0,1,:]),f+limit(res[...,1,0,:])),-2)


def readout(g,j,v,hist):
    (pairs,beta,inv)=hist[0][j]
    u,amp=encode(g,j,v)
    ker=torch.stack([a@b.transpose(1,2)for a,b in zip(bases(u),pairs)],1)
    k=ker[:,:,None]
    pred=(k@beta).permute(0,3,1,2,4)
    cover=((k@inv)*k).sum(-1).flatten(1,2).transpose(-1,-2)
    return assemble(pred,amp[...,None],prior(g,j,v)),cover
