"""Low-rank update in a fixed space-time basis with learned modal weights.

A row in the dictionary is a solution of a shift recurrence. The index
of the row carries a longitudinal phase, temporal phase, attenuation and
transverse mode. Conditioning on the 67-scalar context only sets the
amplitude, mixing of the innovations, and spatial scale mixture.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C
from . import innovation as I


def atoms(kmax=8,style="Pencil"):
    # Complex modes and their quadratures are stored as real rows.
    # Signed k, positive omega, and stationary rows with both phases.
    f=np.array([.0,.38,.76,1.24,1.86,2.65])
    w=np.arange(4)
    k=np.linspace(-1.85,1.85,kmax)
    x=np.stack(np.meshgrid(w,k,f,indexing="ij"),-1).reshape(-1,3)
    m,k,omega=x.T
    # Extend the dictionary with concentrated advective and
    # purely decaying rows. Reflection of these spatial responses
    # is supplied by the input coordinate frames.
    turn=np.stack(np.meshgrid(w,[.0,.56,-.56,1.25],[.0,.38,.92,1.55],indexing="ij"),-1).reshape(-1,3)
    a,b,c=turn.T
    d=np.concatenate((.055+.018*k*k,.40+.05*b*b))
    m,k,omega=np.concatenate((x,turn),0).T
    dct=np.cos(np.pi*(w[None]+.5)*m[:,None]/4.)
    if style=="Axial":k=0.*k
    if style=="Timeless":omega=0.*omega
    depth=np.arange(1,11,dtype=float)
    time=np.arange(-1.,3.)
    phase=k[:,None,None]*depth-omega[:,None,None]*time[:,None]
    envelope=np.exp(-d[:,None,None]*(depth-1))
    z=(np.exp(1j*phase)*envelope)[:,:,None]*dct[:,None,:,None]
    z=np.vstack((z.real,z.imag)).reshape(len(z)*2,-1)
    norm=np.sqrt((z*z).sum(0)/len(z))
    z=z/norm.mean()
    if style=="Permute":
        z=z[:,np.random.default_rng(338539).permutation(160)]
    assert z.shape==(512,160)
    return torch.as_tensor(z/np.sqrt(512.),dtype=torch.float32)


NAMES=("Pencil","Axial","Timeless","Permute","Fixed","Skip","Read",
       "Response","NoFront","PlainDirect","Balanced","Affine","Wide")


class Reader(nn.Module):
    def __init__(self,style,data=None):
        super().__init__()
        assert style in NAMES
        self.style=style
        self.map=I.Encode(data,style=="PlainDirect")
        w=384 if style=="Wide" else 320
        self.read=nn.Sequential(nn.Linear(432,w),C.Unit(w),C.Unit(w),nn.LayerNorm(w))
        self.pre=nn.Linear(w,16)
        self.signal=nn.Linear(w,512)
        self.select=nn.Linear(8,512,bias=False)
        self.register_buffer("basis",atoms(style=style))
        self.solve=nn.Sequential(nn.Linear(w+16,w),C.Unit(w),nn.LayerNorm(w),
                                 nn.Linear(w,2*w),nn.SiLU(),nn.Linear(w*2,160))
        self.base=nn.Linear(w,160)
        self.conf=nn.Sequential(nn.Linear(w+48,128),nn.SiLU(),nn.Linear(128,4))

    def forward(self,x):
        f,u,sign,t=self.map(x)
        h=self.read(f)
        mean,s=self.pre(h).chunk(2,-1)
        inv=.07+nn.functional.softplus(s+.9)
        e=(u-mean)*inv
        nll=(.5*e.square()-inv.log()).mean((1,2))[:,None]
        z=e.detach()
        if self.style=="Affine":z=e
        if self.style=="NoFront":z=u
        if self.style=="PlainDirect":
            z=0.*z
            nll=nll*0.
        b=5.*(z*.2).tanh()
        # The same two learned conditional factors generate a whole
        # space-time transfer, including the observed-innovation sign.
        lhs=self.signal(h)
        rhs=self.select(b)
        if self.style=="Fixed":lhs=1.+0.*lhs
        dyn=(lhs*rhs)@self.basis
        if self.style in ("Skip","PlainDirect"):dyn=0.*dyn
        if self.style=="Response":
            source=b*0.
        else:source=u
        if self.style=="PlainDirect":source=0.*source
        a=torch.cat([h,source,b],2)
        if self.style=="Read":a=torch.cat([h,0.*source,0.*b],2)
        prior=self.base(h)
        delta=self.solve(a)
        scale=40.*t
        def restore(p):
            return p.gather(2,self.map.undo[None].expand(len(x),-1,-1))*sign*scale[:,None]
        v=restore(prior+.98*delta+dyn*.75)
        mean=v.mean(1)
        initial=restore(prior).mean(1)
        small=v.detach().index_select(2,self.map.core)
        m=small.mean(1)
        ref=initial.detach().index_select(1,self.map.core)
        conf=self.conf(torch.cat([h.detach().mean(1),m,ref,(small-m[:,None]).square().mean(1)],1))
        return mean,(initial,v,scale,nll,conf,I.rms(e.flatten(1)))


def loss(p,y,q,m):
    base,view,scale,nll,confidence,norm=q
    c=m.map.core
    f=lambda a:a.index_select(-1,c)
    d=p-y
    err=I.rms(f(d),.00002)
    prior=I.rms(f(base-y),.00002)
    ref=I.rms(f(y),.00002)
    r=err+.24*I.rms(d,.00004)+.084*I.rms(view-y[:,None],.0001).mean(1)
    v=r+.136*prior
    a=.50 if m.style=="Balanced" else .38
    source=(.01+I.rms(y)).rsqrt().clamp(.25,5.)
    main=((1.-a)*source+a/scale.clamp_min(.045))*v
    target=torch.cat([err<ref,err<prior,2.*err<ref,2.*err<prior],1).float()
    cal=nn.functional.binary_cross_entropy_with_logits(confidence,target)
    return main.mean()+.03*nll.mean()+.02*cal
