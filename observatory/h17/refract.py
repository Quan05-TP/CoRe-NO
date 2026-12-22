"""Observation-conditioned distance and time transfer in a real modal basis.

Encode propagation in separable normal, tangential and temporal factors.
A single fit for all 500 values. A causal trace pair determines the phase
probes and the amount of cross-scale rotation, with normal wavenumber,
travel frequency and attenuation inferred per sample. No equation ID.
"""
import torch,numpy as np,math
from torch import nn
from . import propagation as P
from ..h15 import orbit,reader,coherence,innovation,operator as op
from ..h15.source import rms

def project(a,b,c,s):
    # M=R(theta) diag(exp(-i k d)) R(theta)^T
    p=c*a+s*b
    q=c*b-s*a
    return torch.stack((c*p,s*p,-s*q,c*q),-3)

def witness(plan,g):
    # Build observed, oriented trace pairs. Use the union layout to keep
    # masks explicit, including the asymmetry of the oldest measurements.
    ops=[np.diag([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:ops+= [m[::-1]for m in ops[:4]]
    xy=(plan[:,:2]-9.5)*2
    loc=sorted({(int(v[0]),int(v[1]),int(t)) for a in ops
                for v,t in zip(xy@a.T,plan[:,2])})
    sites=torch.as_tensor(loc).float()
    return torch.stack((sites[:,0]*.5+5,sites[:,1]*.5+5.5,sites[:,2]),1)

class Lift(nn.Module):
    def __init__(self,p,m,h,k,variant):
        super().__init__()
        self.k=k
        self.kind=variant
        tangential,initial=P.harmonics(k)
        self.prior=nn.Parameter(initial.clone())
        self.speed=nn.Linear(h,4*k)
        self.head=nn.Linear(h,5*k)
        self.speed.weight.data.mul_(.08)
        self.speed.bias.data.zero_()
        self.head.weight.data.mul_(.14)
        self.head.bias.data.zero_()
        self.head.bias.data[4*k:]=.35
        # Sine and cosine responses with DCT spatial traces. Keep both
        # time directions to quantify the delay of the current observation.
        obs=witness(p,m)
        frequencies=initial[:,0]*obs[:,1:2]-initial[:,2]*obs[:,2:3]
        prob=torch.stack((frequencies.cos(),frequencies.sin()),-1)
        ax=torch.cos((math.pi/10)*tangential[:,0]*obs[:,:1])
        d=obs[:,2]
        w=(d>=np.median(d.numpy())).float()
        filt=(prob[:,None]*ax[:,None,:,None]*torch.stack((w,1-w),1)[:,:,None,None]).flatten(1)*.2
        # k x two channels x 10. Fixed transverse basis avoids frequency relabeling.
        cross=torch.cos((math.pi/10)*(torch.arange(10)+.5)*tangential[:,:,None])
        op.register(self,dict(coord=obs,probe=filt,foot=cross,pr=initial,
            depth=torch.arange(1.,11.),clock=torch.tensor([-3.5,-1.5,-.5,.5,1.5])))
        self.lag=nn.Linear(6*k,h,bias=False)

    def correlate(self,x):
        # x[n,g,sites]. Phase correlation between disjoint time blocks.
        q=(x@self.probe).reshape(*x.shape[:-1],2,self.k,2)
        u,v=q.unbind(-3)
        a,b=u.unbind(-1)
        c,d=v.unbind(-1)
        w=torch.stack((a*c+b*d,a*d-b*c),-1)
        w=w/(1+w.detach().norm(dim=-1,keepdim=True))
        if self.kind=="NoPilot":u,v,w=[s*0 for s in (u,v,w)]
        return self.lag(torch.cat((u,v,w),-1).flatten(-2))

    def law(self,h):
        a,b,c,d=self.speed(h).tanh().chunk(4,dim=-1)
        if self.kind=="Frozen":a,b,c,d=a*0,b*0,c*0,d*0
        l,r,w=self.prior.unbind(-1)
        if self.kind=="NoDistance":l,r,a,b=l*0,r*0,a*0,b*0
        omega=w+.45*c
        if self.kind=="NoTime":omega=omega*0
        return torch.stack((l+.17*a,r+.17*b),-1),omega,.04+.039*d

    def coeff(self,h):
        a,b,r=self.head(h).split((2*self.k,2*self.k,self.k),-1)
        if self.kind=="NoMix":r=r*0
        r=r[...,None]
        c=(1-r*r)/(1+r*r)
        s=2*r/(1+r*r)
        return project(a.unflatten(-1,(-1,2)),b.unflatten(-1,(-1,2)),c,s)

    def evaluate(self,v,center):
        # Evaluate simultaneous phases. Compute only the central portion
        # for archives without intermediate states.
        k=self.k
        amp,normal,omega,decay=v
        n,g=omega.shape[:2]
        amp=amp.reshape(n,g,2,2,k,2)
        # Separable basis. Time and distance factors share the same
        # quadrature and commute for fixed h. First contract wave number.
        sites=slice(3,7)if center else slice(0,10)
        d=self.depth[sites]
        t=self.clock[-1:]if center else self.clock
        phi=(omega[:,:,None,:,None,None]*t[:,None]-
             normal.transpose(-1,-2)[...,None,None]*d)
        env=torch.exp(-decay[:,:,None,:,None,None]*d)
        phase=torch.stack((phi.cos()*env,-phi.sin()*env),4)
        u=torch.einsum("bgefkq,bgekqtd->bgfktd",amp,phase)
        return torch.einsum("bgfktd,kfx->bgtxd",u,self.foot[:,:,sites]).flatten(2)/math.sqrt(k)


class Refract(P.Path):
    def __init__(self,p,gram,g,kind,h=192,k=24):
        super().__init__(p,gram,g,"Coupled",h,4,k)
        self.kind=kind
        self.map=Lift(p,g,h,k,kind)
        if len(self.map.coord)!=self.s:raise ValueError("probe positions")
    def encode(self,z):
        e,s=P.groups((z@self.filter).view(len(z),3,-1))
        f,r,a=e.unbind(1)
        v=rms(z@self.rate)
        pilot=rms(z[:,:8]-z[:,8:16])
        power=torch.cat((s,v,pilot),1)
        power=torch.cat((power,.25*power.log()),1)[:,None].expand(-1,self.g,-1)
        x=torch.stack([z,(f-r)*.7071,(f+r+a)*.57735],1)@self.mat
        q=x.reshape(len(z),3,self.g,self.s).transpose(1,2)
        state=self.enc(torch.cat([q.flatten(2),self.mask.expand(len(z),-1,-1),power],2))
        state=state+self.map.correlate(.72*q[:,:,0]+.28*q[:,:,1])
        for layer in self.layers:state=layer(state)
        return state,(v+.002).pow(.73)[:,None]
    def decode(self,state,gain,count=0):
        params=self.map.coeff(state),*self.map.law(state)
        signed=gain*self.sign[None,:,None]
        y=self.map.evaluate(params,True)
        parts=y.gather(2,self.output.expand(len(y),-1,-1))*signed
        aux=None
        if count:
            field=self.map.evaluate(tuple(a[-count:]for a in params),False)
            aux=(field.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return parts.mean(1),parts,aux

def build(name,kind,data):
    return Refract(reader.geometry(name),innovation.products(data["fit"]),reader.group(name),kind)
