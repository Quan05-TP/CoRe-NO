"""Conditional response fields in a transport-adapted set of coordinates.

Training data alone define a drive decomposition. A signed, centered excitation
enters linearly at every site. The rest conditions the propagator. The model
also computes a shared low-order physical continuation for trace layouts.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from .response import scale_fit,valid_inputs,coordinate


def covariates(x,mask):
    """Detect signed forcing slots using sign balance over active values."""
    v=x[...,2:].double()
    keep=mask[...,None]
    n=keep.sum((0,1))
    mass=(v.abs()*keep).sum((0,1))
    beta=(v.square()*keep).sum((0,1))
    threshold=1.e-5*(beta/n.clamp_min(1)).sqrt()
    use=(v.abs()>threshold)&keep
    cnt=use.sum((0,1))
    sign=(v.sign()*use).sum((0,1)).abs()
    asym=(v*keep).sum((0,1)).abs()
    centered=(sign<.22*cnt)&(asym<.22*mass)&(cnt>.04*n)
    # Time or position slots having the same values on every training
    # object describe a fixed domain. They cannot be experimental changes.
    if mask.all():
        same=v.std(0,unbiased=False).mean(0)<1e-5*(1+v.abs().mean((0,1)))
        centered=centered&~same
    return centered


def excitation(train):
    """Retain only signed slots predictive of changes in the measured fields.

    Each coordinate has to change sign across objects, and a linear fit
    to its boundary moments must reduce leave-object-out error for the
    mean or the first spatial moments. This is an association diagnostic.
    """
    x,mask=train['x'],train['xm']
    proposed=covariates(x,mask)
    v=x[...,2:].double()
    intensity=(v.square()*mask[...,None]).sum(1)
    root=intensity.mean(0).sqrt().clamp_min(1.e-9)
    active=proposed&(intensity.sqrt().std(0,unbiased=False)>.08*root)
    if not active.any() or len(x)<12:
        return torch.zeros_like(active)
    scaled=(v/root).masked_fill(~mask[...,None],0.)
    desc=global_bank(torch.cat((x[...,:2],scaled),2),mask)[:,:,2:]
    y=train['y'].double()
    q=coordinate(train['q'].double())[:,:,:6]
    w=train['w'].double()
    moments=((q*w[...,None]).transpose(1,2)@y).flatten(1)
    target=moments-moments.mean(0)
    base=target.square().mean(0)
    for j in torch.where(active)[0].tolist():
        h=desc[:,:,j]
        h=h-h.mean(0)
        u,s,_=torch.linalg.svd(h,full_matrices=False)
        val=s.square()
        a=val/(val+.01*val.max().clamp_min(1.e-12))
        leverage=(u.square()@a+1./len(h)).clamp_max(.999)
        residual=(target-(u*a)@(u.T@target))/(1.-leverage[:,None])
        norm=base.clamp_min(1.e-9)
        reduction=(base-residual.square().mean(0))/norm
        active[j]=((base>.001*base.max())&(reduction>.15)).any()
    return active


def quadrature(x,mask,q):
    """Multi-scale and directional integral features, linear in slot values."""
    p=x[...,:2]
    v=x[...,2:]
    d=q[:,:,None,:]-p[:,None,:,:]
    dx,dy=d.unbind(-1)
    r2=dx.square()+dy.square()
    m=mask[:,None].to(x)
    r=(r2+.0001).sqrt()
    count=m.sum(2,keepdim=True).clamp_min(1.)
    def norm(k):
        u=k*m
        return u/u.sum(2,keepdim=True).clamp_min(1.e-12)
    a=norm((.0025+r2).reciprocal().square())
    h=norm((.01+r2).reciprocal())
    far=norm((.1+r2).reciprocal())
    wake=norm(torch.exp(-dy.square()/(.003+.04*dx.abs()))*torch.sigmoid(20.*dx))
    nx,ny=dx/r,dy/r
    ln=-r.log()*m/count
    # Distance, tangential direction and occupancy do not carry drive values.
    loc=torch.stack(((a*r).sum(-1),(a*dx).sum(-1),(a*dy).sum(-1),
                     (a*nx).sum(-1),(a*ny).sum(-1),ln.sum(-1),
                     (a*nx*ny).sum(-1),(a*(nx.square()-ny.square())).sum(-1)),dim=-1)
    fields=torch.cat([b@v for b in (a,h,far,wake,ln,a*nx,a*ny,
                                    h*nx,h*ny,h*nx*ny,h*(nx.square()-ny.square()))],-1)
    return fields,loc


def global_bank(x,mask):
    """Project signals on input-coordinate oscillations and face products."""
    p=x[...,:2]
    k=torch.arange(1,6,device=x.device,dtype=x.dtype)
    phase=p[...,None]*(math.pi*k)
    edge=torch.cat((torch.ones_like(p[...,:1]),2*p-1,
                    torch.exp(-8.*p),torch.exp(-8.*(1-p))),dim=-1)
    harmonic=torch.cat((phase.cos().flatten(-2),phase.sin().flatten(-2)),dim=-1)
    both=torch.cat((edge,harmonic,
                    (2*p[...,:1]-1)*phase[...,1,:].sin(),
                    (2*p[...,1:2]-1)*phase[...,0,:].sin()),dim=-1)
    w=(both*mask[...,None]).transpose(1,2)
    w=w/w.abs().sum(2,keepdim=True).clamp_min(1e-6)
    desc=w@x
    # Keep signed amplitudes and condition information separately.
    return desc


def standard(x,mask):
    return scale_fit(x,mask,tuple(range(x.ndim-1)))


class Coordinates(nn.Module):
    """Fixed train-only coordinate change, with a linear excitation branch."""
    @torch.no_grad()
    def __init__(self,train,force_all=False,signed_only=False):
        super().__init__()
        x,m=train['x'],train['xm']
        self.channels=x.shape[-1]-2
        signed=covariates(x,m) if signed_only else excitation(train)
        if force_all:
            signed=torch.zeros_like(signed)
        mu,sd=standard(x[...,2:],m)
        mu=mu.masked_fill(signed,0.)
        self.register_buffer('mu',mu)
        self.register_buffer('sd',sd)
        self.register_buffer('signed',signed)
        # Each branch has a fixed width to allow exact parameter controls.
        h,g,l=self.extract(train)
        for k,v,w in [('h',h,torch.ones(len(x),dtype=torch.bool,device=x.device)),
                      ('g',g,train['w']>0),('l',l,train['w']>0)]:
            mean,scale=standard(v,w)
            if k=='h':
                drive=torch.cat((signed.new_zeros(2),signed)).repeat(37)
                mean=mean.masked_fill(drive,0.)
                scale=torch.where(drive,scale.clamp_min(.03),scale)
            if k=='g':
                mean=mean.masked_fill(signed.repeat(11),0.)
                scale=torch.where(signed.repeat(11),scale.clamp_min(.03),scale)
            self.register_buffer(k+'mean',mean)
            self.register_buffer(k+'scale',scale)
        self.register_buffer('hm',torch.cat((signed.new_zeros(2),signed)).repeat(37))
        self.register_buffer('gm',signed.repeat(11))

    def extract(self,d):
        z=d['x']
        m=d['xm']
        raw=(z[...,2:]-self.mu)/self.sd
        v=torch.where(self.signed,raw,raw.clamp(-8,8))
        x=torch.cat((z[...,:2],v),-1).masked_fill(~m[...,None],0.)
        h=global_bank(x,m).flatten(1)
        gl=[quadrature(i,j,k) for i,j,k in zip(x.split(12),m.split(12),d['q'].split(12))]
        g,l=[torch.cat(a) for a in zip(*gl)]
        return h,g,l

    @torch.no_grad()
    def forward(self,d):
        valid_inputs(d)
        h,g,l=self.extract(d)
        h=(h-self.hmean)/self.hscale
        g=(g-self.gmean)/self.gscale
        l=((l-self.lmean)/self.lscale).clamp(-5,5)
        q=d['q']
        return dict(drive=h.masked_fill(~self.hm,0.),local=g.masked_fill(~self.gm,0.),
                    context=h.masked_fill(self.hm,0.).clamp(-6,6),
                    shape=torch.cat((coordinate(q),g.masked_fill(self.gm,0.).clamp(-6,6),l),-1),
                    q=q)


class Lift(nn.Module):
    """A conditional linear response and a nuisance field.

    With fixed masks, conditioning slots, geometry and fitted buffers, this
    model is affine in the signed inputs. Joint models drop this identity.
    """
    def __init__(self,variant='Lift',width=128):
        super().__init__()
        self.variant=variant
        w=width
        self.enc=nn.Sequential(nn.Linear(296,w),nn.SiLU(),nn.Linear(w,w*2))
        self.loc=nn.Sequential(nn.Linear(88,w),nn.SiLU(),nn.Linear(w,w))
        self.map=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,w))
        self.global_drive=nn.Linear(296,w,bias=False)
        self.local_drive=nn.Linear(66,w,bias=False)
        self.offset=nn.Sequential(nn.SiLU(),nn.Linear(w,4))
        self.coupler=nn.Sequential(nn.SiLU(),nn.Linear(w,w))
        self.impulse=nn.Linear(w,4,bias=False)
        self.reduce=nn.Linear(w,w,bias=False)
        self.param=nn.Linear(296,w,bias=False)

    def forward(self,d):
        if 'y' in d:
            raise ValueError('target labels are not model inputs')
        x,v=d['drive'],d['local']
        t,s=d['context'],d['shape']
        if self.variant in ('JointLift','SharedJoint'):
            t=t+x
            s=torch.cat((s[...,:14],s[...,14:80]+v,s[...,80:]),-1)
        scale,bias=self.enc(t).chunk(2,-1)
        z=self.loc(s)
        u=z*(1.+scale[:,None])+bias[:,None]
        y=u+self.map(u)
        h=self.global_drive(x)[:,None]+self.local_drive(v)
        # Two independent linear paths to retain a response coefficient when
        # one spatial channel is weak or the boundary is far away.
        ampl=self.coupler(y)
        h=h*ampl+self.reduce(self.param(x))[:,None]*torch.tanh(z)
        return self.offset(y)+self.impulse(h)
