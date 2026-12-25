"""Frozen, source-disjoint examples for risk estimation and calibration.

Every trajectory produces four correlated views. The memory and both
calibration sets are separated by complete source states. Nothing in
this file depends on the query exterior, a filename, or a returned label.
"""
import torch
from continuum25 import intake as I
from inverse29 import generators
from escape30 import scenes,rollout,curriculum
from . import stokes,scatter,carrier,convection,crossflow,atlas,plates

# Per earlier calibration bank split, the three older sources contain
# 8 x 24 x 32 complete groups, no optimizer states. The first 4 files
# on each worker feed memory, the next 10 fit and the final 10 verify.
OLD=(1024,2560,2560)


def partition(z,sizes):
    assert z.ndim==3 and z.size(1)==4 and z.size(2)==91 and sum(sizes)==len(z)
    a,b,c=z.split(sizes)
    def view(y):
        ix=torch.arange(len(y),device=y.device)
        return y[ix,ix%4]
    return a.flatten(0,1),view(b),view(c)


def split(older,more,osc):
    table=[]
    for x in older:
        # Old source ordering is slot, file, base, quartet member.
        q=x.permute(1,0,2,3,4).reshape(-1,4,91)
        table.append(partition(q,OLD))
    for x,parts in more:
        y=torch.cat([x[:,:,:75],x[:,:,75+I.CORE]],2)
        table.append(partition(y,parts))
    memory,fit,cal=[torch.cat(v)for v in zip(*table)]
    a,b=osc.chunk(2,0)
    fit=torch.cat([fit,a])
    cal=torch.cat([cal,b])
    x=torch.cat([fit,cal])
    assert torch.isfinite(memory).all() and torch.isfinite(x).all()
    assert len(fit)==len(cal)
    return memory,x,len(fit)


def source(mode,cal,device):
    x,_,y,_=cal
    old=torch.cat([x,y],1).reshape(3,8,24,32,4,91)
    with curriculum.exact():
        smaller=(256,1024,1024)
        large=(1024,4096,4096)
        mid=(512,2048,2048)
        tiny=(192,672,672)
        z=scenes.bank(mode,sum(smaller),device,3151051)
        draws=[(v,smaller)for v in z]
        draws.append((generators.bank(mode,sum(smaller),device,3151053)[1],smaller))
        draws.append((scatter.generate(mode,sum(large),device,3151055),large))
        draws.append((stokes.generate(mode,sum(large),device,3151057),large))
        draws.append((rollout.generate(mode,sum(mid),device,3151059),mid))
        draws.append((carrier.generate(mode,sum(mid),device,3151061),mid))
        draws.append((crossflow.generate(mode,sum(mid),device,3151063),mid))
        # Randomize whole states before selecting one of four views.
        # Consecutive batches were simulated with distinct ages and cadences.
        g=torch.Generator(device=device).manual_seed(3151067)
        def permute(z):
            return z[torch.randperm(len(z),generator=g,device=device)]
        pool=permute(convection.generate(mode,sum(tiny),device,3151065,h=16))
        extra=permute(plates.generate(mode,768,device,3151069,h=16,batch=64))
        pool[192+288:864]=extra[:384]
        pool[864+288:]=extra[384:]
        draws.append((pool,tiny))
        oscillator=atlas.oscillator(2048,device,3151067)
        memory,allrows,n=split(old,draws,oscillator)
    assert len(memory)==(3*1024+4*256+2*1024+3*512+192)*4
    assert n==3*2560+4*1024+2*4096+3*2048+672+1024
    return (memory[:,:75],memory[:,75:]),allrows[:,:75].contiguous(),allrows[:,75:].contiguous(),n
