"""Feature interface for full-history transmission and matched controls.

One sample is a pair only at loss evaluation. The model sees one history,
one request, and no group, sensor decisions, pairing or validation labels.
"""
import torch,numpy as np
from . import inputs83 as p,source91 as src,train83 as old,chart81 as ch
from . import network80 as net,layout74 as l
from .design80 import ctr,rms

# Two 97-dimensional channels (level, change) plus 9 previous increments.
# p supplies relative units and the patch outcomes independently.
N=20
D=203
F=p.FEAT+N*D
STEP=F+18
ROW=2*STEP+1


def full(h,g):
    lo,hi,t,_,_=net.keys(g,h.device)
    x=h[:,lo].double()
    y=h[:,hi].double()
    a=h[:,t].double()
    m=ctr(.5*(x+y))
    d=ctr(y-x)
    v=x[...,:9]-a
    def scale(x):return x/rms(x)[...,None]
    # Inputs are contrasts. The lag is kept uncentered. Fields with a
    # uniform shift of all readings in a block are indistinguishable here.
    out=torch.cat((scale(m),scale(d),scale(v)),-1)
    assert out.shape==(len(h),20,D)
    return out.flatten(1).float()


def pack(features,additional):
    return torch.cat((features[...,:p.FEAT],additional,features[...,p.FEAT:]),-1)


def prepare(h,q,g,block=32):
    data=[]
    for a,b in zip(h.split(block),q.split(block)):
        raw,scale=p.compose(a,b,g)
        extra=full(a,g)[:,None,:].expand(-1,q.size(1),-1)
        data.append((pack(raw,extra),scale))
    return tuple(map(torch.cat,zip(*data)))


def read(t):
    h=t[:,p.FEAT:F].unflatten(1,(N,D))
    return (*p.read(t[:,:p.FEAT]),h)


def pair(batch):
    return batch[:,:2*STEP].unflatten(1,(2,STEP)),batch[:,-1:]


def lossvec(model,batch):
    a,mask=pair(batch)
    x=a.flatten(0,1)
    value=model(x[:,:F])
    u=value*x[:,-2:-1]
    y=x[:,F:F+16]
    err=(u-y).unflatten(0,(-1,2))
    # Evaluate the error and the difference of errors. Twins are always
    # forwarded individually. Their two denominators are exactly shared.
    dist=lambda a:(a.square().mean(-1)+.000005).sqrt()
    base=dist(err).mean(1)
    diff=dist((err[:,0]-err[:,1])*.5)
    return base,diff,mask[:,0]


def loss(model,batch,unused):
    base,diff,flag=lossvec(model,batch)
    return (base+.72*flag*model.paired*diff).mean()


@torch.no_grad()
def evaluate(model,z):
    # Predeclare equal mass on analytical and numerical sources within
    # ordinary data and 1/3 on the ambiguity study for model selection.
    pred=[]
    for batch in z.split(128):
        base,diff,mask=lossvec(model,batch)
        pred.append(torch.stack((base,diff,mask),1))
    base,diff,mask=torch.cat(pred).unbind(-1)
    assert torch.isfinite(base).all()and torch.isfinite(diff).all()
    old0=torch.arange(len(z),device=z.device)<p.base.older.TOTAL//2
    g=z[:,STEP-1]
    results=[]
    for gap in l.GAPS:
        keep=g==gap
        results.extend([float(base[keep&old0].mean()),float(base[keep&(~old0)&(mask==0)].mean()),
                    float(base[keep&(mask>0)].mean()),float(diff[keep&(mask>0)].mean())])
    return results
