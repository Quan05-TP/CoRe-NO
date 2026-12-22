"""Learn a pair of coupled, retarded propagation modes on each radial slice.

Two tangential frequencies can exchange energy as they move into the
unseen volume. The temporal frequency is shared within a pair. The two
eigen-wavenumbers, damping and a conditional reciprocal rotation govern
all distances and times. No trainable head bypasses the generator.
"""
import math
import numpy as np
import torch
from torch import nn
from ..h15 import coherence,orbit,innovation,operator as op
from ..h15.source import rms

def mapping(g):
    transforms=[np.diag([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:transforms+= [m[::-1]for m in transforms[:4]]
    pos=np.indices((10,10)).reshape(2,-1)*2-9
    order=np.stack([((s@pos+9)//2).T@np.array([10,1])for s in transforms])
    full=order[:,None,:]+np.arange(5)[None,:,None]*100
    return torch.tensor(full.reshape(g,-1),dtype=torch.long)

def locations():
    t,i,j=np.indices((5,10,10)).reshape(3,-1)
    # Midpoint of each signed interval in units of saved frames.
    r=np.array([-3.5,-1.5,-.5,.5,1.5])
    return torch.from_numpy(np.stack([r[t],i+.5,j+1.],1)).float()

def harmonics(num):
    # DCT pairs. The last high modes are rare. Duplicates give different
    # hypotheses for dispersion, including oppositely travelling waves.
    k=torch.arange(num)
    a,b=map(torch.tensor,([0,0,1,0,1,2,0,1,2,3,0,1],
                          [1,2,2,3,3,4,4,5,7,6,8,9]))
    tangential=torch.stack((a[k%12],b[k%12]),1).float()
    f=(.16+.67*((k+.5)*.7548776662%1.))
    dir=torch.where((k//3)%2==0,1.,-1.)
    lo=math.pi*dir*(.05+.68*((k+.73)*.414213562%1.))
    hi=math.pi*dir*(.09+.81*((k+.42)*.618033989%1.))
    omega=torch.where(k%3==0,lo.abs()*.268,torch.where(k%3==1,f,1.52*f))
    return tangential,torch.stack([lo,hi,omega],1)

class Transfer(nn.Module):
    def __init__(self,h,k=48,kind="Coupled"):
        super().__init__()
        self.k=k
        self.kind=kind
        self.width=8*k
        self.head=nn.Linear(h,5*k)
        self.head.weight.data.mul_(.12)
        self.head.bias.data.zero_()
        self.head.bias.data[4*k:]=.35
        tangential,freq=harmonics(k)
        pos=locations()
        if kind=="Shuffled":
            pos[:,2]=torch.tensor([5,10,2,9,1,7,3,8,6,4])[pos[:,2].long()-1].float()
        foot=torch.cos((math.pi/10)*tangential[:,:,None]*pos[:,1])
        op.register(self,dict(foot=foot,init=freq,space=pos[:,2],time=pos[:,0]))
        self.change=nn.Parameter(torch.zeros_like(freq))
        self.damp=nn.Parameter(torch.zeros(k)-2.4)
    def generator(self):
        # One set of frequencies across all destinations. Negative normal
        # numbers allow a component to travel back towards an exterior trace.
        a,b,w=(self.init+.76*self.change.tanh()).unbind(-1)
        if self.kind=="Static":w=w*0.
        if self.kind=="Flat":a=a*0.;b=b*0.
        return torch.stack((a,b),1),w,.23*torch.sigmoid(self.damp)
    def chart(self,h):
        # For a fixed measured trace the two spectral projectors are
        # complementary. The map is a semigroup at arbitrary real distance.
        raw=self.head(h)
        a,b=raw[...,:4*self.k].reshape(*h.shape[:-1],2,self.k,2).unbind(-3)
        # Rational unit circle coordinates. Sines are bounded for all h.
        r=raw[...,4*self.k:]
        if self.kind=="Isolated":r=r*0
        c=(1.-r.square())/(1.+r.square())
        s=2.*r/(1.+r.square())
        return a,b,c[...,None],s[...,None]
    def coefficients(self,h):
        a,b,c,s=self.chart(h)
        # Rotate into the propagation eigenvectors and back. Retain the
        # two independent phase factors for multiplication by the dictionary.
        p=c*a+s*b
        q=c*b-s*a
        w=torch.stack((c*p,s*p,-s*q,c*q),-3)
        return w.flatten(-3)
    def dictionary(self):
        k,w,damp=self.generator()
        phase=w[:,None,None]*self.time-k[:,:,None]*self.space
        u=torch.stack((phase.cos(),-phase.sin()),-2)
        v=u*torch.exp(-damp[:,None]*self.space)[:,None,None]
        # eigenvector, tangential frequency, frequency pair, quadrature, site
        return (v.transpose(0,1)[:,None]*self.foot.transpose(0,1)[None,:,:,None,:]
               ).reshape(8*self.k,-1)/math.sqrt(self.k)
    def phase_map(self,h,d,t):
        # Diagnostic only. Matrix-valued complex kernel at an arbitrary point.
        _,_,c,s=self.chart(h)
        c=c[...,0]
        s=s[...,0]
        k,w,attenuation=self.generator()
        u=torch.exp(1j*(t*w[:,None]-d*k)-attenuation[:,None]*d)
        p,q=u.unbind(-1)
        cross=c*s*(p-q)
        return torch.stack([c*c*p+s*s*q,cross,cross,s*s*p+c*c*q],-1).unflatten(-1,(2,2))

class Free(nn.Module):
    """Unrestricted direct projection using exactly the same auxiliary supervision."""
    def __init__(self,h):
        super().__init__()
        self.head=nn.Linear(h,500)
        self.head.weight.data.mul_(.12)
        self.head.bias.data.zero_()
    def coefficients(self,h):return self.head(h)
    def dictionary(self):return None


def projections(plan,gram):
    maps=[]
    for s in ("Causal","Reverse","All"):
        f,_=innovation.increments(plan,gram,s)
        maps.append(f.cpu())
    return torch.cat(maps,1)

def groups(x):
    # Smooth sign-preserving compression of anomalous residuals.
    f=rms(x)
    return x/(.045+f),f[...,0]

class Path(nn.Module):
    def __init__(self,plan,gram,group,kind="Coupled",h=192,depth=4,k=48):
        super().__init__()
        self.kind=kind
        self.g=group
        mat,out,sign=coherence.legs(plan,group)
        self.s=mat.size(1)
        ids=mapping(group)
        last=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        if not torch.equal(ids[:,last],last[out]):raise ValueError("orientation")
        op.register(self,dict(filter=projections(plan,gram),rate=orbit.rates(plan),
            mat=mat.flatten(0,1).T,mask=mat.abs().sum(2),order=ids,central=last,
            output=out,sign=sign))
        self.enc=nn.Linear(4*self.s+10,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(depth)])
        self.map=Free(h)if kind=="Free"else Transfer(h,k,kind)
    def encode(self,z):
        e,s=groups((z@self.filter).view(len(z),3,-1))
        f,r,g=e.unbind(1)
        v=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        s=torch.cat((s,v,pilot),1)
        s=torch.cat((s,.25*s.log()),1)[:,None].expand(-1,self.g,-1)
        # Decompose along causal and reverse predictive directions.
        x=torch.stack([z,(f-r)*.7071,(f+r+g)*.57735],1)@self.mat
        orient=x.reshape(len(z),3,self.g,self.s).transpose(1,2).flatten(2)
        state=self.enc(torch.cat([orient,self.mask.expand(len(z),-1,-1),s],2))
        for layer in self.layers:state=layer(state)
        return state,(v+.002).pow(.73)[:,None]
    def decode(self,state,gain,count=0):
        c=self.map.coefficients(state)
        d=self.map.dictionary()
        y=c[:,:,self.central]if d is None else c@d[:,self.central]
        signed=gain*self.sign[None,:,None]
        parts=y.gather(2,self.output.expand(len(c),-1,-1))*signed
        prediction=parts.mean(1)
        aux=None
        if count:
            field=c[-count:] if d is None else c[-count:]@d
            aux=(field.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return prediction,parts,aux
    def components(self,z):
        p,b,_=self.decode(*self.encode(z))
        return p,b,torch.ones_like(b)/self.g
    def forward(self,z):return self.decode(*self.encode(z))[0]
    def loss(self,z,y,count):
        p,_,a=self.decode(*self.encode(z),count)
        risk=op.objective(p,y[:,:16])
        if not count:return risk
        target=y[-count:,16:].reshape(count,5,100)
        pred=a.reshape(count,5,100)
        # Fixed supervision on all positions and intermediate times.
        gap=op.objective(pred,target)
        rate=op.objective(pred[:,2:]-pred[:,1:-1],target[:,2:]-target[:,1:-1])
        return risk+.24*gap+.06*rate
