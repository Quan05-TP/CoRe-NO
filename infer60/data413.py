"""FD-DOT structured training inputs, fixed training-only normalization and visible samples."""
from pathlib import Path
import sys,math,numpy as np,torch
import torch.nn.functional as F
from .registry import ar
from .optics408 import ROOT as DATA
LOCK="bd6f2479796e85cb5f7f64821a4ed64c4400c3363c40f238a20e478fc794e69e"
def load(home,split,limit=None):
    manifest=home/DATA/"sealed.json"
    assert ar.stamp(manifest)==LOCK and split in ("train","val")
    raw=ar.get(manifest)
    def get(k):
        r=raw["data"][split+"/"+k]
        f=manifest.parent/r["file"]
        assert ar.stamp(f)==r["sha"]
        a=np.load(f,allow_pickle=False,mmap_mode="r")
        assert list(a.shape)==r["shape"]
        return torch.from_numpy(np.array(a[:limit],copy=True)).cuda()
    x,p,y=[get(k)for k in "XPY"]
    mask=torch.ones_like(x[...,0],dtype=torch.bool)if split=="train"else get("m").bool()
    assert mask.sum(1).min()>0 and x[~mask].abs().sum()==0 and p[~mask].abs().sum()==0
    return x,p,mask,y
def units(x):
    return x.new_tensor([.045,.074])
def scale(x,p,m):
    assert x.shape[-1]==6 and p.shape[-1]==4
    x=(x-x.new_tensor([.824,.703,.574,.576,.68,.672]))/x.new_tensor([.06,.096,.132,.022,.034,.046])
    p=p/p.new_tensor([25.,25.,1.,1.])
    return x.clamp(-8.,8.)*m[...,None],p*m[...,None]
def target(y):
    return (y-y.new_tensor([.108,.252]))/units(y)
def result(y):
    return (y*units(y)+y.new_tensor([.108,.252])).clamp_min(0.)
def sample(data,rng,B=48,amount=None):
    x,p,m,y=data
    ids=torch.randint(len(y),(B,),generator=rng,device="cuda")
    u=x[ids]
    score=torch.rand(B,256,generator=rng,device="cuda")
    # Keep an independent uniform random size in [1,256] per training scan.
    count=torch.randint(1,257,(B,1),generator=rng,device="cuda")
    valid=score.argsort(dim=1)<count
    xx,pp=scale(u,p[ids],valid)
    return xx,pp,valid,target(y[ids])
def batch(data):
    x,p,m,y=data
    xx,pp=scale(x,p,m)
    return xx,pp,m,target(y)
def accuracy(z,y):
    # Same normalized units for loss and scoring. RMS separately per volume and property.
    e=z-y
    w=e.square().mean((1,2,3)).sqrt()
    loc=e-e.mean((1,2,3),keepdim=True)
    q=loc.square().mean((1,2,3)).sqrt()
    return torch.cat([w,q],1)
