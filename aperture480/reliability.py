"""Prediction-only evidence from the profiled local residual geometry.

All quantities use normalized receiver coordinates. A row of P is the
image response to a unit measurement. The derivative columns are normalized
with respect to physical step sizes, never normalized per sample to unit norm.
"""
import math,torch
from torch.nn import functional as F

def dirs(dev,family):
    idx=torch.arange(32,device=dev)
    sector=torch.eye(4,device=dev).repeat_interleave(8,dim=1)
    if family=='sector':return sector
    if family=='all':return torch.eye(32,device=dev)
    if family=='hybrid':
        q=torch.arange(1,5,device=dev)[:,None]*math.pi*(idx[None]+.5)/32
        return torch.cat([sector,.5*q.cos()])
    raise KeyError(family)

def tangent(y,w,family,clock=2.,gain=.085):
    # y is the complex spectrum from the measured record.
    u=dirs(y.device,family)
    phase=torch.arange(y.size(2),device=y.device)*(-2.j*math.pi/2030.)
    f=torch.stack([clock*phase*y,gain*y],dim=1)
    x=torch.view_as_real(f)
    t=x[:,:,None]*u[None,None,:,:,None,None]
    return t.flatten(1,2).flatten(2)*w

def transform(y,tt,gg):
    phase=torch.arange(y.size(-1),device=y.device)*(-2.*math.pi/2030.)
    return y*torch.polar(gg.exp()[...,None],tt[...,None]*phase)

def profiled_solve(model,y,z=None,family='sector',clock=2.,gain=.085,strength=.006):
    t=tangent(y,model.w,family,clock,gain)
    v=model.data(y)
    u=v@model.P if z is None else model.update(z,v)
    r=v-u@model.A.T
    back=(t.flatten(0,1)@model.P).view(len(y),t.shape[1],-1)
    residual=t-(back.flatten(0,1)@model.A.T).view_as(t)
    S=residual@t.transpose(1,2)
    S=(S.transpose(1,2)+S)*.5
    S.diagonal(dim1=1,dim2=2).add_(strength)
    L=torch.linalg.cholesky(S)
    b=torch.cholesky_solve(t@r[...,None],L)
    return u,back,L,b,r

def calibrate(model,y,cycles=4,family='sector',strength=.006,clock=2.,gain=.085):
    y0=y
    tt=torch.zeros_like(y[...,0].real)
    gg=torch.zeros_like(tt)
    u=dirs(y.device,family)
    for _ in range(cycles):
        x,back,L,b,r=profiled_solve(model,y,None,family,clock,gain,strength)
        dt,dg=(b[...,0].reshape(len(y),2,-1)@u).unbind(1)
        tt=(tt+.85*clock*dt.clamp(-1.1,1.1)).clamp(-7.,7.)
        dg=dg-dg.mean(1,keepdim=True)
        gg=(gg+.85*gain*dg.clamp(-1.5,1.5)).clamp(-.3,.3)
        y=transform(y0,-tt,-gg)
    return y,tt,gg

def ambiguity(model,y,damp,family='sector',clock=2.,gain=.085,strength=.006):
    u,B,L,b,_=profiled_solve(model,y,None,family,clock,gain,strength)
    E=torch.linalg.solve_triangular(L,B,upper=False)*math.sqrt(damp)
    signed=(b.transpose(1,2)@B)[:,0]
    return E.view(len(y),-1,256,256),signed.view(len(y),256,256)

def bands(v):
    """Observable per-pixel and paired-contrast sensitivity loss, no wrap."""
    out=[v.square().sum(1)]
    for i in (1,4,12):
        for a,b in ((0,i),(i,0),(i,i),(i,-i)):
            u=v.roll((-a,-b),(-2,-1))
            if a:u[..., -a:,:]=v[..., -a:,:]
            if b>0:u[..., -b:]=v[..., -b:]
            if b<0:u[..., :-b]=v[..., :-b]
            out.append(.5*(u-v).square().sum(1))
    return torch.stack(out,dim=1)

def drift(y,ids,mode,salt=74291):
    """Deterministic per-record draws. No record identifier reaches a predictor."""
    if mode=='clean':return y,y.new_zeros(y.shape[:2]).real,y.new_zeros(y.shape[:2]).real
    # Table creation once per condition per process, with independent streams.
    if not hasattr(drift,'lut'):drift.lut={}
    key=(str(y.device),int(salt))
    if key not in drift.lut:
        gen=torch.Generator(device=y.device).manual_seed(salt)
        drift.lut[key]=torch.randn(40000,2,32,device=y.device,generator=gen).clamp(-2.5,2.5)
    z=drift.lut[key][ids]
    if mode.startswith('sector'):
        k=float(mode[6:])
        dt=z[:,0,:4].repeat_interleave(8,dim=1)*k
        g=z[:,1,:4].repeat_interleave(8,dim=1)*.07
    elif mode.startswith('smooth'):
        k=float(mode[6:])
        a=torch.arange(32,device=y.device)[None]*2.*math.pi/32
        h=torch.arange(1,4,device=y.device)[:,None]*a
        u=torch.cat([h.sin(),h.cos()],0)/math.sqrt(3.)
        dt=(z[:,0,:6]@u)*k
        g=(z[:,1,:6]@u)*.07
    elif mode.startswith('independent'):
        k=float(mode[11:])
        dt=z[:,0]*k
        g=z[:,1]*.07
    else:raise ValueError(mode)
    g-=g.mean(1,keepdim=True)
    return transform(y,dt,g),dt,g
