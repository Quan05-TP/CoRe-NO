"""Fit a conditional risk surface using magnitude-resolved signed transfers."""
import math
import numpy as np
import torch
from torch import nn
from ..h15 import coherence,operator,innovation,orbit,laws,reader
from ..h15.source import norm,rms
from ..h16 import modes

# RMS radius measured relative to a quantity available from the exterior.
CUTS=(.16,.40,.77,1.36,2.60)
BINS=len(CUTS)+1

def scale(z,rate):
    a=rms(z[:,:8]-z[:,8:16])
    b=rms(z@rate)
    return torch.sqrt(.82*a*a+.18*b*b+.005**2)

def rms2(x):
    return x.square().mean(-1,keepdim=True)

def cost(v,w,b,nu):
    return (w*(nu+rms2(v[:,None]-b)).sqrt()).sum(1)

def step(v,w,b,nu):
    u=w*(nu+rms2(v[:,None]-b)).rsqrt()
    return (u*b).sum(1)/u.sum(1).clamp_min(1.e-10)

def minimum(w,b,nu,steps=4):
    v=torch.zeros_like(b[:,0])
    for _ in range(steps):v=step(v,w,b,nu)
    return v

def sigmoid_bins(radius,edges):
    # Exact one-hot membership at fit time. No bin label enters inference.
    i=(radius>=edges[None]).sum(-1,keepdim=True)
    return (i==torch.arange(len(edges)+1,device=radius.device)).to(radius.dtype)

@torch.no_grad()
def paths(data,plan):
    """Ridge projection of the signed field, conditional on a radial bin.

    Balance solvers by sampling weight. Form a bounded direction feature
    per case so a single silent trace cannot determine the energy scale.
    The bin is identified in training only. Compute all projections on a
    query and learn their relevance from the observed signal.
    """
    device=data[0][0].device
    d=orbit.rates(plan).to(device)
    edges=torch.tensor(CUTS,device=device)
    joint=torch.zeros((BINS,91,91),device=device,dtype=torch.float64)
    for x,y in data:
        for a,q in zip(x.split(16384),y.split(16384)):
            z,s=norm(a)
            c=scale(z,d)
            r=rms(q)/s/c
            part=sigmoid_bins(r,edges)
            v=torch.cat((z,q/(rms(q)+.001*s*c)),1)
            joint+=(v.T@(v[None]*part.T[:,:,None])).double()/len(x)
    g=joint.mean(0)
    h=joint+.025*g
    gram=h/(h[:,:75,:75].diagonal(dim1=1,dim2=2).mean(1)[:,None,None].clamp_min(.0001))
    A=gram[:,:75,:75]+.011*torch.eye(75,device=device)
    B=gram[:,:75,75:]
    inv=torch.linalg.inv(A)
    q=inv.sum(2,keepdim=True)
    P=inv-q@q.transpose(1,2)/q.sum(1,keepdim=True)
    means=P@B
    det=torch.linalg.slogdet(A)[1]+q.sum((1,2)).log()
    phase=modes.innovations(plan,innovation.products(data))
    prior=(joint[:,:75,:75].diagonal(dim1=1,dim2=2).sum(1)+.01)
    prior=prior/prior.sum()
    return dict(maps=means.transpose(1,2).flatten(0,1).T.float().cpu(),
       precision=P.flatten(0,1).T.float().cpu(),det=det.float().cpu(),priors=prior.float().cpu(),
       filt=phase.transpose(1,2).flatten(0,1).T.cpu(),rate=d.cpu())

class Surface(nn.Module):
    def __init__(self,plan,data,group,kind="Risk",h=192,depth=4):
        super().__init__()
        self.kind=kind
        self.group=group
        m,out,sign=coherence.legs(plan,group)
        self.size=m.size(1)
        bank=paths(data,plan)
        operator.register(self,dict(**bank,mask=m.abs().sum(-1),order=m.flatten(0,1).T,
             dest=out,inv=out.argsort(1),sign=sign,basis=laws.dct(),
             cuts=torch.tensor(CUTS),radius=torch.tensor([.081,.285,.57,1.02,1.80,3.92])))
        dim=4*self.size+14+BINS*(16+2)
        self.stem=nn.Linear(dim,h)
        self.blocks=nn.ModuleList([coherence.Pool(h,True)for i in range(depth)])
        self.conditional=nn.Linear(h,16*(BINS+1))
        self.radius_head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h//2),nn.SiLU(),nn.Linear(h//2,3*BINS))
        self.mix=nn.Parameter(torch.full((1,BINS,1),.60))
        for layer in (self.conditional,self.radius_head[-1]):
            layer.bias.data.zero_()
            layer.weight.data.mul_(.10)

    def encode(self,z):
        n,g=len(z),self.group
        C=scale(z,self.rate)
        a=rms(z@self.rate)
        r=rms(z[:,:8]-z[:,8:16])
        e=(z@self.filt).view(n,4,75)
        sd=rms(e)
        x,l,s,d=(e/(sd+.05)).unbind(1)
        odd=(l-s)*.7071
        smooth=(l+s+d)*.57735
        if self.kind=="NoOrder":odd=odd*0.
        if self.kind=="NoSpace":x=x*0.
        obs=torch.stack([z,odd+.35*x,smooth+.35*x],1)
        panel=(obs@self.order).reshape(n,3,g,self.size).transpose(1,2).flatten(2)
        q=(z@self.precision).view(n,BINS,75)
        log=(((q*z[:,None]).sum(-1)/74.).clamp_min(.0001)).log()
        ll=-.5*(self.det+74*log)
        ll=(ll-ll.amax(1,keepdim=True)).clamp_min(-80.)
        # Full conditional maps, shared across sample orientation actions.
        b=(z@self.maps).view(n,BINS,16)
        if self.kind=="NoBank":
            b=b*0.;ll=ll*0.;log=log*0.
        low=torch.cat([r,a,C,sd.squeeze(-1)],1)
        stats=torch.cat([low,.25*low.log(),.05*ll,.25*log],1)
        v=(b/(.14+rms(b)))[:,None].expand(n,g,-1,-1).gather(3,self.inv[None,:,None].expand(n,-1,BINS,-1))
        oriented=v*self.sign[None,:,None,None]
        t=self.stem(torch.cat([panel,self.mask.expand(n,-1,-1),oriented.flatten(2),
                               stats[:,None].expand(-1,g,-1)],-1))
        for layer in self.blocks:t=layer(t)
        return t,b,C,ll

    def resolve(self,z):
        n,g=len(z),self.group
        t,base,c,ll=self.encode(z)
        u=self.conditional(t).view(n,g,BINS+1,16)
        ids=self.dest[None,:,None].expand(n,-1,BINS+1,-1)
        q=(u@self.basis.T).gather(3,ids)*self.sign[None,:,None,None]
        q=q.mean(1)
        common=q[:,:1]
        v=base*self.mix+common+.42*q[:,1:]
        if self.kind=="Tied":v=v.mean(1,keepdim=True).expand_as(v)
        # Project onto the unit ball of the RMS norm. All radial moments
        # are positive and dominate the norm of the signed first moment.
        direction=v/(1.+rms2(v)).sqrt()
        logits,level,spread=self.radius_head(t.mean(1)).chunk(3,-1)
        prior=self.priors.log()+.04*ll
        mass=(prior+logits).softmax(1)[:,:,None]
        radius=self.radius*torch.exp(.50*level.tanh())
        b=direction*radius[:,:,None]
        nu=(radius.square()*(1.+.36*spread.sigmoid()))[:,:,None]-rms2(b)
        nu=nu.clamp_min(.00001)
        return c,mass,b,nu,radius,logits+prior

    def infer(self,z):
        c,w,b,nu,r,_=self.resolve(z)
        v=minimum(w,b,nu)
        if self.kind=="Mean":v=(w*b).sum(1)
        return v*c,(w.squeeze(2)*r).sum(1,keepdim=True)*c-cost(v,w,b,nu)*c,c,w,b,nu

    def forward(self,z):return self.infer(z)[0]

    def objective(self,z,y):
        c,w,b,nu,r,logits=self.resolve(z)
        v=minimum(w,b,nu)
        if self.kind=="Mean":v=(w*b).sum(1)
        p=v*c
        risk=operator.objective(p,y)
        target=y/c
        amp=rms(target)
        good=sigmoid_bins(amp,self.cuts)
        ce=-(good*logits.log_softmax(1)).sum(-1).mean()
        # Stable targets for the two radii. Extreme tails clipped in the
        # auxiliary task only. Always keep the raw target in the risk.
        clip=target*(10./amp).clamp_max(1.)
        mag=rms(clip)
        error=rms2(b-clip[:,None]).squeeze(-1)
        s2=nu.squeeze(-1)+rms2(b).squeeze(-1)
        rel=self.radius
        aux=error/rel.square()+.44*((mag-r)/rel).square()+.12*((mag.square()-s2)/rel.square()).square()
        match=(good*aux).sum(-1).mean()
        if self.kind=="Moments":return ce+.7*match
        if self.kind=="Direct":return risk
        return risk+.028*ce+.038*match

def build(layout,kind,data,h=192):
    return Surface(reader.geometry(layout),data["fit"],reader.group(layout),kind,h)
