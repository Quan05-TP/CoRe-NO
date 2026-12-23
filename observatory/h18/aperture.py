"""Can the observed stations support a propagating mode?

Build relative tests from first and second differences without assuming
a common physical frame duration. A small aperture need not imply
unobservability. It can also mean a uniform field, an evanescent wave, a
steady boundary or simultaneous zeros. Estimate this effect from data.
"""
import torch
from torch import nn
import numpy as np
from ..h15.source import rms
from ..h15 import reader,operator,orbit,innovation,coherence
from ..h17 import propagation as P

def probe(z):
    # 16 shared measurements, independent of the chosen extension.
    recent=z[:,:8]
    d=recent-z[:,8:16]
    relative=d/rms(d).clamp_min(1.e-6)
    y=relative.reshape(len(z),4,2)
    h=recent.reshape(len(z),4,2)
    u,v=y.unbind(-1)
    m,l=h.unbind(-1)
    d1=(u-v)
    d0=(m-l)
    def censored(a):return (.0004/(.0004+a.square())).mean(-1)
    def minimum(a):return .16*a.abs().amin(1).clamp_min(1.e-6).log()
    return torch.stack([censored(relative),censored(d0),censored(d1),
            minimum(relative),minimum(d0),minimum(d1),
            relative.abs().mean(-1),relative.abs().amax(-1)*.4,
            (u*v).mean(1),((u+v).abs()*.5).mean(1),
            ((u+v)*(m+l)).mean(-1)*.25,(d0*d1).mean(-1)*.25,
            relative.mean(1),.23*rms(d).squeeze(-1).log()],1)

def geometry(plan):
    idx={tuple(v):i for i,v in enumerate(plan)}
    pos=np.stack([np.arange(75),np.arange(75)]).T
    for i,(x,y,t)in enumerate(plan):
        waits=sorted([int(t-s)for a,b,s in plan if a==x and b==y and s<t])
        if waits:pos[i]=[i,idx[(x,y,t-waits[0])]]
    delta=np.eye(75)-np.eye(75)[pos[:,1]]
    dt=-delta@plan[:,2]
    # Nearest spatial differences parallel to the exposed surface and
    # opposite-side differences at the same time.
    dif=plan[:,None]-plan[None]
    dist=np.linalg.norm(dif[:,:,:2],axis=2)
    def contrast(mask):
        near=np.where(mask & (dif[:,:,2]==0),dist,np.inf)
        st=np.argmin(near,1)
        same=~np.isfinite(near.min(1))
        st[same]=np.arange(75)[same]
        return np.eye(75)-np.eye(75)[st]
    short=contrast((dist>=1.)&(dist<=3.))
    far=contrast(dist>=9.)
    rate=delta/np.maximum(1.,-dt[:,None])
    old=delta*((-dt)>1)[:,None]
    return torch.tensor(np.stack([delta,rate,short,far,old]),dtype=torch.float32)

def rates(a):
    n=len(a)
    d,v,u,b,h=a.unbind(1)
    def rel(x):return x/(rms(x)+1.e-5)
    def cross(x,y):return (x*y).mean(1)
    x,y,w,o,t=map(rel,(d,v,u,b,h))
    # A vanishing temporal difference from one end of a wide aperture
    # can coexist with a well resolved signal on its opposite end.
    r=torch.stack([cross(y,w),cross(y,o),cross(x,w),cross(x,o),
            cross(x,t),cross(w,o),cross(y,t),cross(x,y),
            y.abs().mean(-1),w.abs().mean(-1),o.abs().mean(-1),t.abs().mean(-1),
            rms(u).log()[:,0]*.22,rms(v).log()[:,0]*.22,
            rms(h).log()[:,0]*.22,rms(b).log()[:,0]*.22],1)
    return r


def filters(plan,data):
    g=innovation.products(data)
    fs=[innovation.increments(plan,g,s)[0].T.cpu() for s in ("Causal","Reverse")]
    return torch.cat([geometry(plan),torch.stack(fs)],0).flatten(0,1).T.contiguous()


class Aperture(P.Path):
    """Infer dynamic strain and wave arrival from one partial trace.

    A learned mixing matrix acts on oriented spatial and temporal
    derivatives. Its three rows separate inward time, cross-front
    interference, and the remaining station information. Use the same
    conditioning for all branches, including direct and free controls.
    """
    def __init__(self,name,data,kind,h=192,k=48):
        nn.Module.__init__(self)
        from . import advance,pencil
        self.kind=kind
        plan=reader.geometry(name)
        g=reader.group(name)
        self.g=g
        M,out,sign=coherence.legs(plan,g)
        self.s=M.size(1)
        mask=M.abs().sum(-1)
        last=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        operator.register(self,dict(filter=filters(plan,data["fit"]),rate=orbit.rates(plan),
            mat=M.flatten(0,1).T,mask=mask,order=P.mapping(g),central=last,output=out,sign=sign))
        self.mix=nn.Sequential(nn.Linear(38,72),nn.SiLU(),nn.Linear(72,22))
        self.mix[-1].weight.data.mul_(.2)
        self.mix[-1].bias.data.zero_()
        self.enc=nn.Linear(5*self.s+38,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(4)])
        if kind.startswith("Free"):
            self.map=P.Free(h)
        elif kind.startswith("Pencil"):
            self.advance=pencil.Stage(h,k,pencil.subspace(data,k,"Response"),"Response")
        else:
            scheme=dict(Separate="Separate",NoMix="NoTimeMix",Shallow="Shallow",Implicit="Implicit",
                        Scramble="Scramble",Static="Static",Constant="Constant").get(kind,"Kinetic")
            self.advance=advance.Channel(h,k,scheme)

    def encode(self,z):
        raw=(z@self.filter).view(len(z),7,-1)
        e,s=P.groups(raw)
        v=rms(z@self.rate)
        a=probe(z)
        b=rates(raw[:,:5])
        if self.kind=="NoPilot":a=a*0.
        if self.kind=="NoLag":b=b*0.
        cond=torch.cat([a,b,.2*s.log(),.2*v.log()],1)
        controls=self.mix(cond)
        w=controls[:,:21].view(len(z),3,7)
        weight=controls[:,21:]
        signal,deriv,space,wide,lag,first,last=e.unbind(1)
        if self.kind=="NoLag":
            signal=signal*0.;deriv=deriv*0.;wide=wide*0.;space=space*0.;lag=lag*0.
            e=torch.stack([signal,deriv,space,wide,lag,first,last],1)
        base=torch.stack([.62*(first-last)+.24*deriv,.52*(last+first)+.21*space,
                        .71*signal+.21*wide+.22*lag],1)
        if self.kind=="Fixed":w=w*0.
        routed=base+.39*(w.tanh()@e)
        y=(torch.cat([z[:,None],routed],1)@self.mat).view(len(z),4,self.g,self.s).transpose(1,2).flatten(2)
        h=self.enc(torch.cat([y,self.mask.expand(len(z),-1,-1),cond[:,None].expand(-1,self.g,-1)],-1))
        for layer in self.layers:h=layer(h)
        if self.kind=="NoGain":weight=weight*0.
        amp=(v+.002).pow(.73)*torch.exp(1.1*weight.tanh())
        return h,amp[:,None]

    def decode(self,state,gain,count=0):
        if self.kind.startswith("Free"):return super().decode(state,gain,count)
        from .advance import Advance
        return Advance.decode(self,state,gain,count)

def build(name,kind,data):return Aperture(name,data,kind)
