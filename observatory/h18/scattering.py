"""Partial wave analysis and nonlinear phase coupling on sparse sensor arrays.

For each oriented component use separate local time jets and two groups of
stations. Cross power includes the odd quadrature, needed to encode order.
An operator composes signed complex arrivals in a common observation frame.
The conjugate products are invariant to a common phase. The linear carrier
retains that phase for a signed interior prediction.
"""
import math
import numpy as np
import torch
from torch import nn
from ..h15 import reader,innovation,coherence,operator,orbit,laws
from ..h15.source import rms,norm
from ..h16 import modes
from ..h17 import propagation as P,ascent
from . import moments

def points(plan,g):
    ops=[np.diag([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:ops+=[m[::-1]for m in ops[:4]]
    return torch.tensor(sorted({(int(x),int(y),int(t))for a in ops
                               for (x,y),t in zip((plan[:,:2]*2-19)@a.T,plan[:,2])})).float()

def angles(k):
    i=torch.arange(k)
    u=torch.tensor([0.,1.,2.,3.,4.,1.,2.])[i%7]
    # Symmetric prior on the sign of the normal wavenumber. Sensor
    # spacing is irregular, frequencies are in radians per cell/frame.
    v=math.pi*(.095+.79*((i+.25)*.61803398875%1.))*torch.where((i//2)%2==0,1.,-1.)
    r=math.pi*(.025+.52*((i+.625)*.7548776662%1.))
    return torch.stack((u*math.pi/10,v,r),1)

def grouped(plan,g,k):
    pos=points(plan,g)
    a,b,t=pos.T
    tangential=a/2
    normal=b/2+5.5
    x=torch.stack([tangential,normal,t],1)
    nu=angles(k)
    # Complex analysis uses conjugate phase for positive frequencies.
    q=-(x@nu.T)
    basis=torch.stack((q.cos(),q.sin()),2)
    early=t<=(-8 if g==8 else -2)
    low=(b<0).float()
    stages=torch.stack((early.float(),(~early).float(),low,1-low),1)
    w=stages/stages.sum(0,keepdim=True).sqrt()
    return (w[:,None,:,None]*basis[:,:,None]).reshape(len(x),k*8)

def cross(v,w):
    # Components of conjugate(v)*w, with v and w in (...,2).
    x,y=v.unbind(-1)
    a,b=w.unbind(-1)
    return torch.stack((x*a+y*b,x*b-y*a),-1)


def phase(s):
    """Observed cross-spectra for sparse, irregular samples.

    The windows are fixed real weights. The value can depend on the mask
    and is not an unbiased spectral density. Return carrier amplitudes too.
    """
    early,late,low,high=s.unbind(-2)
    return torch.cat([cross(early,late),cross(low,high),
                      cross(early+late,low-high)],-1)

def absorb(x):return x/(1.+.24*x.square()).sqrt()

class Triad(nn.Module):
    """Trainable closed triplets with complex, local interaction amplitude.

    p and q have independent signed wavenumbers. Their product is restricted
    to the matched sum phase. A conjugation switch allows difference phases.
    The update is performed at the incident edge, before transport. In the
    absence of an interaction term the first two components propagate alone.
    """
    def __init__(self,h,k,kind):
        super().__init__()
        self.k,self.kind=k,kind
        a=angles(2*k).view(2,k,3).clone()
        a[0,:,0]*=.40
        a[1,:,0]*=1.45
        a[1,::2]*=-1
        r=P.locations()
        # Shift phase origin to the center of the segment.
        x=torch.stack([r[:,1]-5,r[:,2]-5.5,r[:,0]-1.5],1)
        operator.register(self,dict(seed=a,grid=x))
        self.offset=nn.Parameter(torch.zeros_like(a))
        self.miss=nn.Parameter(torch.zeros_like(a[0]))
        self.head=nn.Linear(h,8*k)
        self.head.weight.data.mul_(.26)
        self.head.bias.data.zero_()
        self.coupling=nn.Parameter(torch.full((1,1,k,2),.62))

    def dictionary(self):
        a,b=(self.seed+.76*self.offset.tanh()).unbind(0)
        c=a+b
        if self.kind=="Unmatched":c=c+1.4*self.miss.tanh()
        k=torch.stack([a,b,c],1)
        if self.kind=="NoPhase":
            k=k*torch.tensor([1.,0.,1.],device=k.device)
        phase=k@self.grid.T
        return torch.stack([phase.cos(),-phase.sin()],2).flatten(0,2)/math.sqrt(self.k)


    def coefficients(self,x):
        n,g=x.shape[:2]
        p,q,v,t=self.head(x).view(n,g,self.k,4,2).unbind(-2)
        u,w=p.unbind(-1)
        a,b=q.unbind(-1)
        ab=torch.stack([u*a-w*b,u*b+w*a],-1)
        # Complex bilinear transport gates the third frequency. Data
        # control strength independently of its two incident components.
        c=absorb(ab)*(self.coupling+.6*v.tanh())
        if self.kind=="NoMix":c=c*0
        if self.kind=="Independent":c=t
        if self.kind=="Swapped":c=c.roll(1,2)
        return torch.stack([p,q,c],-2).flatten(2)

class Scattering(P.Path):
    def __init__(self,plan,data,g,kind,h=192,k=40,a=20):
        nn.Module.__init__(self)
        self.kind,self.g,self.a=kind,g,a
        mat,out,sign=coherence.legs(plan,g)
        self.s=mat.size(1)
        ids=P.mapping(g)
        last=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        operator.register(self,dict(filter=ascent.choose(plan,data),rate=orbit.rates(plan),
            mat=mat.flatten(0,1).T,mask=mat.abs().sum(2),order=ids,central=last,
            output=out,sign=sign,scan=grouped(plan,g,a),dct=laws.dct()))
        self.enc=nn.Linear(4*self.s+12,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for j in range(4)])
        self.phase=nn.Sequential(nn.Linear(a*6,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,h*2))
        self.phase[-1].weight.data.mul_(.33)
        self.phase[-1].bias.data.zero_()
        self.map=P.Free(h) if kind.startswith("Free")else Triad(h,k,kind)
        self.norm=nn.LayerNorm(h)


    def encode(self,z):
        n=len(z)
        f,power=P.groups((z@self.filter).reshape(n,4,75))
        x,l,r,c=f.unbind(1)
        t=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        descriptors=torch.cat([power,t,pilot],1)
        descriptors=torch.cat([descriptors,.25*descriptors.log()],1)
        turns=torch.stack([z,(l-r)*.7071+x*.38,(c+l+r)*.53+x*.31],1)
        y=(turns@self.mat).reshape(n,3,self.g,self.s).transpose(1,2)
        v=torch.cat([y.flatten(2),self.mask.expand(n,-1,-1),
            descriptors[:,None].expand(-1,self.g,-1)],2)
        wave=(y[:,:,0]+.44*y[:,:,1])@self.scan
        q=phase(wave.view(n,self.g,self.a,4,2))
        if self.kind=="NoOrder":q=q.view(n,self.g,-1,2)[:,:,:,0:1].expand(-1,-1,-1,2)
        if self.kind.endswith("NoProbe"):q=0.*q
        shift,dilation=self.phase(absorb(q.flatten(2))).chunk(2,-1)
        state=self.enc(v)
        state=state+shift+.6*dilation*state
        for layer in self.layers:state=layer(state)
        return self.norm(state),(t+.002).pow(.73)[:,None]

    def loss(self,z,y,count):
        v,_,f=self.decode(*self.encode(z),count)
        risk=operator.objective(v,y[:,:16])
        if not count:return risk
        target=y[-count:,16:].view(count,5,100)
        pred=f.view(count,5,100)
        aux=operator.objective(pred,target)
        dt=operator.objective(pred[:,2:]-pred[:,1:-1],target[:,2:]-target[:,1:-1])
        return risk+.24*aux+.06*dt

def build(name,kind,data):
    return Scattering(reader.geometry(name),data["fit"],reader.group(name),kind)
