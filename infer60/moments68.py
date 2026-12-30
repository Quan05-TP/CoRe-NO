"""Identify signed, pilot-conditioned response maps on the exterior.

A fit uses one earlier exterior record from one isolation problem. The
four worlds are early/late crossed with the two spatial sides. Sign flips
are coupled between measurements and responses. For design, no value of
the optional purchase from the current packet appears in these functions.
"""
from functools import lru_cache
import numpy as np
import torch
from .minimax68 import defend,solution
from .bank68 import size,center
from .history67 import indices

RIDGE=.014
NOISE=.018
MASS=.18
STEPS=12
K=8
R=16
P=16
GROUPS=4
TINY=1.e-28


def pilot(v):
    assert v.shape[-1]==27
    z=v.reshape(*v.shape[:-1],3,9)
    old,new=z.diff(dim=-2).unbind(-2)
    scale=(size(new).square()+.25*size(old).square()+
           .0009*size(center(z[...,-1,:])).square()).sqrt()
    unit=scale.clamp_min(TINY).unsqueeze(-1)
    a=center(new[...,:8])/unit
    b=center(z[...,-1,:8])
    b=b/(size(b).unsqueeze(-1)+.8*unit)
    return torch.cat((a,b),-1)/P**.5,unit


@lru_cache(32)
def projection(raw):
    plan=np.frombuffer(raw,dtype=np.int64).reshape(75,3)
    i,j=indices(plan)
    keep=i>=27
    i,j=i[keep],j[keep]
    xy=plan[i,:2]+.5
    angles=np.arctan2(xy[:,0],xy[:,1])
    row=np.stack([f(angles*n)for n in range(1,5)for f in(np.sin,np.cos)],1)
    # Use the leading angular components of the real increments. The same
    # projection is used before (law) and after (reading) the acquisition.
    row-=row.mean(0)
    u,s,_=np.linalg.svd(row,full_matrices=False)
    assert len(i)>=16 and np.sum(s>1.e-8)>=6
    stencil=(np.eye(75)[i]-np.eye(75)[j])
    z=(u*(s>1.e-8)).T@stencil/len(i)**.5
    assert z.shape==(K,75) and not np.any(z[:,:27])
    return np.ascontiguousarray(z.T)


def purchase(v,scale,plan):
    m=projection(np.asarray(plan,dtype=np.int64).tobytes())
    return ((v-v[...,:1])@v.new_tensor(m)/scale).clamp(-2.,2.)


def clip(x,limit):
    return x*(limit/size(x).clamp_min(limit)).unsqueeze(-1)


def separate(x):
    assert x.shape[1]==32
    return x.unflatten(1,(2,2,2,4)).transpose(2,3).reshape(len(x),GROUPS,8,-1)


def condition(x,y,plan,p):
    """Zero-mean Gaussian conditional approximation with odd sign augmentation.

    All pilot-conditioned group weights are computed without using the
    optional readings of the current query. Only history labels enter.
    """
    assert x.ndim==3 and x.size(1)==32 and p.shape[-1]==27
    U,s=pilot(x[...,:27])
    Z=purchase(x,s,plan)
    Y=clip(center(y)/s,3.)
    q,r=pilot(p)
    both=separate(torch.cat((U,Z,Y),-1))
    world=both.transpose(-1,-2)@both/8.
    # Partial pooling preserves PSD. Adding only pilot noise avoids
    # imposing a nonzero change variance in a constant world.
    world=.7*world+.3*world.mean(1,True)
    eye=torch.eye(P,device=x.device,dtype=x.dtype)
    a=world[...,:P,:P]+NOISE*eye
    c=world[...,P:,:P]
    inv=torch.linalg.inv(a)
    rule=c@inv
    cov=world[...,P:,P:]-rule@c.transpose(-1,-2)
    cov=.5*(cov+cov.transpose(-1,-2))
    mean=q[:,None]@rule.transpose(-1,-2)
    ldet=torch.linalg.slogdet(a).logabsdet
    err=((q[:,None]@inv)*q[:,None]).sum(-1)
    likelihood=(-.15*(ldet[...,None]+err)).transpose(1,2)
    nominal=.85*likelihood.softmax(-1)+.15/GROUPS
    return mean.transpose(1,2),cov[:,None].expand(-1,q.size(1),-1,-1,-1),nominal,r


def fit(x,y,plan,p):
    m,c,w,r=condition(x,y,plan,p)
    lo,hi,A,B,q=defend(m,c,w,K,RIDGE,MASS,STEPS)
    bayes,_,D,b=solution(m,c,w,K,RIDGE)
    variance=(m[...,K:].square()+c[...,K:,K:].diagonal(dim1=-2,dim2=-1)).mean(-1)
    null=(variance*w).sum(-1)
    worst=(1.-MASS)*null+MASS*variance.amax(-1)
    # Scores are within the estimated model. Numerical error may affect
    # a tie, so also report the actual optimization gap.
    assert torch.isfinite(hi).all() and (lo<=hi+1.e-7).all()
    return dict(upper=hi,lower=lo,null=worst,nominal=bayes,plain=null,
                A=A,B=B,D=D,b=b,unit=r,prob=w,least=q)


def predict(game,v,plan):
    z=purchase(v,game["unit"],plan)
    def use(o,b):
        y=game[b]+(game[o]@z[...,None]).squeeze(-1)
        return center(y)*game["unit"]
    return use("A","B"),use("D","b")


def decision(x,y,p,plans):
    fields=("upper","lower","null","nominal","plain")
    by=[]
    for i,plan in enumerate(plans):
        d=fit(x[:,:,i],y,plan,p)
        by.append(torch.stack([d[f]for f in fields],-1))
    a=torch.stack(by,2)
    hi,lo,worst,base,zero=a.unbind(-1)
    torch.testing.assert_close(worst,worst[:,:,:1].expand_as(worst),atol=1.e-8,rtol=1.e-8)
    torch.testing.assert_close(zero,zero[:,:,:1].expand_as(zero),atol=1.e-8,rtol=1.e-8)
    return hi,lo,worst,base,zero
