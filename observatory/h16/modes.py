"""Estimate complex propagation using observed delays and a learned generator.

A family of oriented latent spatial modes has per-band damping, phase
velocity, and shear. For every distance, the observation rows and target
difference rows are evaluated from the same generator. Starting from the
source covariance, fit an observation correction and use it to propagate
exterior traces to the hidden target. No component has a target equation
input. See concept.md and tests.py.
"""
from pathlib import Path
import numpy as np,torch,math
from torch import nn
from observatory.h15 import laws,innovation,coherence,orbit,quotient,layout
from observatory.h15.source import norm,rms
from observatory.h15.operator import register

def section(plan):
    # Two disjoint time groups. All directions see the same cutoff.
    t=plan[:,2]
    cut=sorted(set(t))[len(set(t))//2]
    return t<cut

def basis(k,plan,coarse=False):
    """Paired Fourier probes, cycling over directions and dyadic shells."""
    t=torch.arange(k).float()+.5
    a=math.pi*(t*.61803398875%1.)
    level=(t.long()//2)%4
    rad=.385*2.**(.85*level)
    if coarse:rad=rad*0+.80
    # Both signs of frequency for every direction. Vertical and horizontal
    # wave numbers use the same units as the public observation positions.
    sign=2*(t.long()%2)-1
    a=a[::2].repeat_interleave(2)
    kx=rad*a.cos()
    kz=rad*a.sin()
    speed=.155+.18*((t.long()//2)*.719%1.)
    plume=t>k//2
    kz=torch.where(plume,kz*.48,kz)
    freq=torch.where(plume,kz*(.49+.36*level),speed*rad)*sign
    return torch.stack([kx,kz,freq],1)

def wave(coords,k):
    a=coords@k.T
    return torch.stack([torch.cos(a),torch.sin(a)],-1)

def multiply(z,w):
    return torch.stack([z[...,0]*w[...,0]-z[...,1]*w[...,1],
                        z[...,0]*w[...,1]+z[...,1]*w[...,0]],-1)

def conj(z):
    return torch.stack([z[...,0],-z[...,1]],-1)

def innovations(plan,g):
    # Predictions from non-overlapping stations for every held-out trace.
    xy=plan[:,:2]
    dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
    dt=plan[:,None,2]-plan[None,:,2]
    D=[]
    for mask in ((dist>0)&(dt>=0),dt>0,dt<0,np.eye(len(dist))==0):
        K=g.double()
        n=len(K)
        m=torch.as_tensor(mask,dtype=K.dtype,device=K.device)
        eye=torch.eye(n,device=K.device)
        C=(K+eye*.005)*m[:,:,None]*m[:,None,:]+torch.diag_embed(1-m)
        a,b=torch.linalg.solve(C,torch.stack([K*m,m],-1)).unbind(-1)
        W=a+b*((1-a.sum(-1,keepdim=True))/b.sum(-1,keepdim=True).clamp_min(1.e-7))
        E=eye-W
        sd=((E@K*E).sum(1)+.006).clamp_min(.006).sqrt()
        D.append((E/sd[:,None]).T)
    return torch.stack(D).float().cpu()


class Evolution(nn.Module):
    def __init__(self,plan,g,group,kind="Joint",k=48,h=192,depth=4):
        super().__init__()
        self.kind=kind
        self.g=group
        self.k=k
        m,inv,sign=coherence.legs(plan,group)
        self.s=m.size(1)
        pos=quotient.geometry(plan,group==8)
        pos[:,2]=1.5-pos[:,2]
        mask=m.abs().sum(-1)
        early=(pos[:,2]>1.5-float(sorted(set(plan[:,2]))[len(set(plan[:,2]))//2])).float()
        cut=torch.stack([early,1.-early],0)
        count=(mask@cut.T).clamp_min(1.)
        base=basis(k,plan,coarse=(kind=="OneScale"))
        dest=torch.as_tensor(layout.CENTER-9.5,dtype=torch.float32)
        dest=torch.cat([dest.repeat(2,1),torch.tensor([.5,-.5]).repeat_interleave(16)[:,None]],1)
        E=innovations(plan,g)
        register(self,dict(orig=base,source=pos,dest=dest,groupmask=mask,sign=sign,
               rotate=m.view(-1,75).T,idx=inv,cut=cut,units=torch.tensor([.34,.34,.085]),
               count=count.rsqrt(),residual=E.permute(1,0,2).flatten(1),
               DCT=laws.dct(),rate=orbit.rates(plan)))
        self.delta=nn.Parameter(torch.zeros_like(base),requires_grad=kind!="Fixed")
        self.scale=nn.Parameter(torch.zeros(k))
        self.entry=nn.Linear(4*self.s+12,h)
        self.angles=nn.Linear(k*6,h,bias=False)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for i in range(depth)])
        self.readout=nn.Linear(h,k*4)
        self.projection=nn.Linear(h,32)
        for q in (self.readout,self.projection):
            q.weight.data.mul_(.12)
            q.bias.data.zero_()
        self.angles.weight.data.mul_(.6)

    def frequencies(self):
        # Allow frequency drift but keep scale labels ordered at initialization.
        return self.orig+self.units*self.delta.tanh()

    def propagate(self,rows):
        k=self.frequencies()
        Q=wave(self.source,k)
        damping=torch.exp(-self.source[:,2:3]*(.05*torch.nn.functional.softplus(self.scale)))
        if self.kind=="NoPhase":Q=Q*0.
        Q=Q*damping[:,:,None]
        # Compute the two complex matched filters in a single GEMM.
        probe=(Q[:,None]*self.cut.T[:,:,None,None]).flatten(1)
        amps=(rows@probe).view(len(rows),self.g,2,self.k,2)
        a,b=(amps*self.count[None,:,:,None,None]).unbind(2)
        coherence=multiply(conj(a),b)
        den=1.+coherence.square().sum(-1,keepdim=True).sqrt().detach()
        coherence=coherence/den
        if self.kind=="NoOrder":coherence=coherence*0.
        target=wave(self.dest,k)
        kernel=target[16:]-target[:16]
        return a,b,coherence,kernel

    def components(self,z):
        L=self.g
        n=len(z)
        temporal=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        e=(z@self.residual).view(n,4,75)
        scale=rms(e)
        stats=torch.cat([temporal,pilot,scale.squeeze(-1)],1)
        stats=torch.cat([stats,stats.log()*.25],1)
        a,b,c,d=(e/(scale+.045)).unbind(1)
        # Separate symmetric and antisymmetric residuals in time.
        signals=torch.stack((z,a,(b-c)*.7071+(b+c+d)*.34),dim=1)
        orient=(signals@self.rotate).view(n,3,L,self.s).transpose(1,2)
        f=torch.cat([orient.flatten(2),self.groupmask.expand(n,-1,-1),
                     stats[:,None].expand(-1,L,-1)],2)
        x=self.entry(f)
        p,q,r,T=self.propagate(.65*orient[:,:,0]+.35*orient[:,:,1])
        x=x+self.angles(torch.cat([p,q,r],-1).flatten(2))
        for layer in self.layers:x=layer(x)
        # Output in signed propagation coordinates. A new path cannot have
        # one set of wave numbers at the source and another at the receiver.
        a,b=self.readout(x).view(n,L,2,self.k,2).unbind(2)
        carrier=multiply(p,a)+multiply(q,b)
        wave_delta=(carrier.flatten(2)@T.flatten(1).T)/math.sqrt(self.k)
        nonlocal_part,mass=self.projection(x).chunk(2,-1)
        if self.kind=="Carrier":nonlocal_part=nonlocal_part*0.
        if self.kind=="NoTransport":wave_delta=wave_delta*0.
        estimate=wave_delta+(nonlocal_part@self.DCT.T)
        perm=self.idx.expand(n,-1,-1)
        branches=estimate.gather(2,perm)*self.sign[None,:,None]*(temporal+.002)[:,None].pow(.73)
        w=mass.gather(2,perm).softmax(1)
        if self.kind=="Uniform":w=w*0+1./L
        return (branches*w).sum(1),branches,w
    def forward(self,z):return self.components(z)[0]
