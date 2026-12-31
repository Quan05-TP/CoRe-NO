"""Shared source and a reversible normalization for paired neural fits.

The same rows reach all models. The final 18 columns are used only in
the supervised loss. Predictions have no offset oracle, and a perfectly
quiet packet receives a vanishing response even if its history was loud.
"""
from pathlib import Path
import torch,numpy as np
from . import network80 as n,source74 as older,sequence81 as new
from reach53.aperture import GAPS
from reach53.frames import objective_pair
from reach53.budget import digest
from .registry import ar

CHANNELS=n.FEATURES+77
EXTRA=18
SIZE={"field":245760,"choice":81920}


def prepare(h,q,g):
    a,off,u=n.prepare(h,q,g)
    b,c=n.keys(g,h.device)[-2:]
    y=q[:,c].double()-q[:,b].double()
    z=q[:,b[:9]].double()-q[:,:9].double()
    # Scale by local exposure, independently of history. Include the
    # absolute increment as well as the centered part to keep drift.
    level=n.rms(n.ctr(q.double()))
    scale=n.rms(n.ctr(y))+.10*n.rms(z)+.15*n.rms(y)+1.e-7*level
    x=(q.double()-q.double().mean(-1,True))/level
    vals=torch.cat((x,torch.full_like(u,6*GAPS.index(g)+2.),scale/level),1).float()
    return torch.cat((a,vals),1),scale


def rows(h,q,g,y):
    t,s=prepare(h,q,g)
    # A scale factor multiplies prediction and answer. It caps the
    # influence of extreme responses without truncating the response.
    v=y.double()
    r=n.rms(v)
    a=torch.maximum(s,r/12.)
    return torch.cat((t,(v/a).float(),(s/a).float(),torch.full_like(a,float(g),dtype=torch.float32)),1)


def corpus(home,i,role):
    pieces=[]
    for g in older.l.GAPS:
        for k in range(len(older.KINDS)):
            h,x,y=older.fetch(home,i,role,g,k)
            pieces.append(rows(h,x[:,0],g,y))
    for b in range(new.BLOCKS[role]):
        for g,h,x,y in new.data(home/new.SRC,i,role,b):pieces.append(rows(h,x,g,y))
    a=torch.cat(pieces)
    assert a.shape==(SIZE[role],CHANNELS+EXTRA) and torch.isfinite(a).all()
    return a


def lossvec(pred,t):
    w=t[:,-2:-1]
    assert pred.shape==(len(t),16)
    y=t[:,CHANNELS:CHANNELS+16]
    delta=pred*w-y
    def risk(x):
        return (x.square().mean(-1)+.000005).sqrt()
    return .8*risk(n.ctr(delta))+.2*risk(delta)


def loss(model,batch,unused):
    return lossvec(model(batch[:,:CHANNELS]),batch).mean()


@torch.no_grad()
def assess(model,t):
    per=torch.cat([lossvec(model(a[:,:CHANNELS]),a)for a in t.split(512)])
    assert per.isfinite().all()
    old=older.TOTAL
    # Equal validation weight for each source, irrespective of size.
    marks=[]
    for g in older.l.GAPS:
        k=t[:,-1]==g
        marks.extend((float(per[:old][k[:old]].mean()),float(per[old:][k[old:]].mean())))
    return marks


@torch.no_grad()
def prediction(model,h,q,g):
    a,b=prepare(h,q,g)
    return model(a).double()*b
