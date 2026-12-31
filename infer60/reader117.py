"""Paired H116 anchor cache. Sensor values are unchanged from H91."""
from pathlib import Path
import torch
from . import basis91 as base,proxy116 as anchor
from .registry import ar
from .basis91 import l,p

F=base.F+21*16
STEP=F+18
ROW=2*STEP+1


def attach(raw,proxy):
    # Both the anchor and other proposed changes are dimensionless.
    # Cap only the input to the learned adapter. Raw H53 is retained.
    z=proxy/(1.+(.25*proxy.square().mean(-1,True))**2).sqrt().sqrt()
    return torch.cat((raw[...,:base.F],z.flatten(-2),raw[...,base.F:]),-1)


def read(raw):
    return (*base.read(raw[:,:base.F]),raw[:,base.F:F].reshape(-1,21,16))


def prepare(h,q,g,net):
    x,level=base.prepare(h,q,g)
    p=anchor.proxy(net,h,q,g)
    h0=p[:,:20][:,None].expand(-1,q.size(1),-1,-1)
    win=torch.cat((h0,p[:,20:,None]),2)
    u=attach(x,win)
    assert u.shape==(*level.shape,F)
    return u,level


def tape(home,i,role):
    path=home/anchor.ROOT/str(i)
    old=home/anchor.tr.CACHE/str(i)
    a=ar.get(old/f"{role}.json")
    b=ar.get(path/f"{role}.json")
    assert len(a)==len(b)==anchor.tr.SIZE[role]//1024
    for j,(x,y)in enumerate(zip(a,b)):
        assert x["sha"]==y["stream"] and x["gap"]==y["gap"]
        assert x["group"]==j==y["group"] and x["slot"]==i==y["slot"]
        assert y["net"]==anchor.DIGEST[i] and y["clock"]==anchor.CLOCK and y["role"]==role
        assert 0.<=y["check"]<.00015
        yield j,old,path,x,y


def chunk(j,old,path,x,y,device):
    f=f"{y['role']}_{j}.npz"
    z=torch.as_tensor(ar.load(old/f,x["sha"])["raw"],device=device)
    v=torch.as_tensor(ar.load(path/f,y["sha"])["proxy"],device=device)
    signal,mask=base.pair(z)
    out=attach(signal,v)
    assert out.shape==(1024,2,STEP)
    return torch.cat((out.flatten(1),mask),1)


def corpus(home,i,role,device="cuda"):
    parts=[chunk(*args,device)for args in tape(home,i,role)]
    z=torch.cat(parts)
    assert z.shape==(anchor.tr.SIZE[role],ROW) and torch.isfinite(z).all()
    return z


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
