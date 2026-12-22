"""Separate transport that is predictable from the aperture from unresolved motion.

Generate Fourier features on physically retarded paths, compress them to an
operator acting on the observed quotient, and infer a distribution over
coordinate frames. Reversal of a thermal perturbation is coupled to vertical
reflection, unlike a pressure signal. All expert choices remain soft.
"""
import math
import numpy as np
import torch
from torch import nn
from . import orbit,layout
from .source import rms
from .operator import register,mlp
from .laws import dct

def geometry(plan,full):
    xy=(np.asarray(plan)[:,:2]-9.5)*2
    t=plan[:,2]
    group=[np.diag(s) for s in [(1,1),(-1,1),(1,-1),(-1,-1)]]
    if full:group+=[s[::-1] for s in group[:4]]
    coord=np.array(sorted({tuple(g@v)+(int(l),)for g in group for v,l in zip(xy,t)}))
    return torch.tensor(np.column_stack([coord[:,:2]/2,coord[:,2]]),dtype=torch.float32)

def filters(coords):
    """Each pair of rows in a frequency band retains both phases."""
    q=torch.as_tensor(layout.CENTER-9.5,dtype=torch.float32)
    r=q[:,None,:]-coords[None,:,:2]
    x,z=r.unbind(-1)
    d=r.norm(dim=-1)
    delay=1.5-coords[None,:,2]
    raw=[]
    for c in (.165,.201,.244,.305):
        for w in (.7,1.4):
            delta=d-c*delay
            a=torch.exp(-.5*(delta/2.4).square())/d.sqrt()
            raw.extend([a*torch.sin(w*delta),a*torch.cos(w*delta)])
    for c in (.45,.85,1.4,2.25):
        for l in (.7,1.65):
            delta=z.abs()-c*delay
            a=torch.exp(-.5*((x/l).square()+(delta/(l+1.)).square()))
            raw.extend([a*delta,a])
    # Same scaling for in-quadrature interference, remove constant offsets.
    f=torch.stack(raw)
    f=f-f.mean(-1,keepdim=True)
    return f/(f.square().sum(-1,keepdim=True)+.04).sqrt()

class Quotient(nn.Module):
    def __init__(self,plan,variant="Phase",h=128):
        super().__init__()
        self.variant=variant
        self.h=h
        full=variant in ("Full","FullPlain","FullGate")
        mat,out,sign=orbit.tables(plan,full)
        if variant in ("Odd","OddGate"):
            mat*=sign[:,None,None]
        elif variant in ("Dual","DualGate"):
            mat=torch.cat([mat,mat*sign[:,None,None]],0)
            out=torch.cat([out,out],0)
            sign=torch.cat([torch.ones_like(sign),sign])
        else:
            sign=torch.ones_like(sign)
        self.m=mat.shape[0]
        self.s=mat.shape[1]
        coords=geometry(plan,full)
        phi=filters(coords)
        assert phi.shape[-1]==self.s
        self.ch=phi.shape[0]
        rate=orbit.rates(plan)
        reg=dict(mat=mat.view(-1,75).T,mask=mat.abs().sum(-1),out=out,sign=sign,rate=rate,
                 basis=dct(),phi=phi.view(-1,self.s).T)
        register(self,reg)
        self.entry=nn.Linear(2*self.s+4,h)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),
            nn.SiLU(),nn.Linear(2*h,h))for _ in range(3)])
        self.value=nn.Linear(h,32)
        self.coeff=nn.Linear(h,self.ch)
        self.shrink=nn.Linear(h,16)
        for m in (self.value,self.coeff,self.shrink):
            m.bias.data.zero_()
            m.weight.data.mul_(.15)
        self.shrink.bias.data.fill_(1.)

    def components(self,z):
        r=rms(z@self.rate)
        r0=rms(z[:,:8]-z[:,8:16])
        s=torch.cat([r,r0,r.log()*.25,r0.log()*.25],-1)
        rows=(z@self.mat).view(len(z),self.m,self.s)
        a=self.entry(torch.cat([rows,self.mask.expand(len(z),-1,-1),s[:,None].expand(-1,self.m,-1)],2))
        for block in self.blocks:a=a+block(a)
        p,logs=self.value(a).chunk(2,2)
        if self.variant not in ("Plain","FullPlain"):
            # The phase can reverse through a signed coefficient. The same
            # coefficient acts on every hidden cell along a propagation path.
            resp=(rows@self.phi).view(len(z),self.m,self.ch,16)
            p=p+(.22*self.coeff(a).tanh()[:,:,:,None]*resp).sum(2)
        ids=self.out.expand(len(z),-1,-1)
        p=p.gather(2,ids)*self.sign[None,:,None]
        mass=logs.gather(2,ids).softmax(1)
        f=p*mass
        v=f.sum(1)
        if self.variant.endswith("Gate"):
            # Shared controlled shrinkage of the signed spectral subspace.
            diag=self.shrink(a).mean(1).sigmoid()
            v=((v@self.basis)*diag)@self.basis.T
        gain=(r+.002)**.73
        return v*gain,p*gain[:,None],mass

    def forward(self,z):return self.components(z)[0]
