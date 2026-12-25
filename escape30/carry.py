"""Conditional ensemble built from propagated exterior innovations.

A latent path is a map from signed measurements to a strip of changes.
Propagate a *single* projected history under random learned phase and
amplitude, with shared states across distance. All paths use the same
slow/fast scale dispatcher. The spread is trained on individual futures,
not on the distribution of the conditional means of other examples.
"""
import torch
from torch import nn
from continuum25 import orbit as O, channels as C
from . import council,innovation
from .response import root,energy


class Paths(council.Candidates):
    def __init__(self,mode,key,data=None):
        super().__init__(mode,"PointRef",data)
        self.point=key in ("FastPoint","DualPoint","SignalPoint")
        self.style=key
        self.residual=key in ("Evolve","Dual","FastPoint","Both","Signal","SignalPoint",
                              "DualPoint","Detach","Instant","NoRotation","StaticOnly","Detached")
        self.past_loss=key not in ("Instant","Signal","SignalPoint")
        self.independent=key in ("Detach","Detached","FastPoint","Evolve","SignalPoint","Signal")
        self.fast=key in ("FastPoint","Both","Dual","DualPoint","Evolve","Instant","NoRotation","Detach")
        self.reference=key in ("Clean","FastPoint","Evolve","Signal","SignalPoint")
        edge,level,lift,white=innovation.stats(mode,data)
        self.register_buffer("edge",edge)
        self.register_buffer("level",level)
        self.register_buffer("lift",lift)
        self.register_buffer("motion",white)
        self.tendency=nn.Sequential(nn.Linear(352,256),nn.SiLU(),C.Unit(256),nn.LayerNorm(256))
        self.shape=nn.Linear(256,256)
        self.project=nn.Linear(168,128,bias=False)
        self.velocity=nn.Linear(256,192)
        self.slow=nn.Linear(384,160)
        if self.fast:
            self.merge=nn.Linear(256,512,bias=False)
        if not self.point:
            self.raw=nn.Sequential(nn.Linear(768,320),nn.SiLU(),nn.Linear(320,256))
            self.turn=nn.Linear(256,self.k*64)
            self.growth=nn.Linear(256,self.k*64)
            self.emit=nn.Linear(128,64 if self.past_loss else 16,bias=False)
            self.novel=nn.Linear(256,self.k*(64 if self.past_loss else 16))

    def carry(self,features,h):
        a,b=features.chunk(2,-1)
        u,v,s=self.velocity(h).chunk(3,-1)
        angle=.78*s.tanh()
        om=2./(1.+angle.square())
        cos,sin=om-1.,om*angle
        if self.style=="NoRotation":cos,sin=cos*0.+1.,sin*0.
        return torch.cat(((a*cos-b*sin)*u,(b*cos+a*sin)*v),2)

    def forecast(self,x):
        z,sign,norm=self.coordinates(x)
        lev,inc,r,size=innovation.normalize(x,self.edge,self.level,self.lift)
        change=40.*size*r
        unit=change.clamp_min(1.e-8)
        scale=r.clamp_min(1.e-8)
        # Level evolves slowly for a moving disturbance superimposed on
        # a large geotherm. Couple collapse only to a *measured* ratio.
        w=((.16/scale).log()*1.83).sigmoid()
        if self.style=="StaticOnly":w=w*0.
        combined=norm+w*(change-norm)
        h=torch.cat((lev,inc),2)*sign
        u=h@self.motion
        c=torch.cat((z[:,:,-4:],r[:,None].expand(-1,4,-1),root(lev),root(inc),
                     w[:,None].expand(-1,4,-1)),2)
        feat=torch.cat([h,u,c,z[:,:,:8]],2)
        slow=self.tendency(feat)
        src=self.project(h)
        mobile=self.carry(src,slow)
        smooth=self.slow(torch.cat([self.shape(slow),mobile],-1))
        latent=self.read[0](z)
        if self.fast:
            latent=latent+self.merge(slow)*(.155+.56*w[:,None])
        for layer in list(self.read)[1:]:latent=layer(latent)
        ans=self.out(latent)
        if self.reference:
            ans=ans*(1.-w[:,None])+.24*w[:,None]*ans
        ans=ans*combined[:,None]
        coeff=.18+.65*w if self.residual else .38+.56*w
        g=ans+(coeff*change)[:,None]*smooth
        perm=self.restore[None].expand(len(x),-1,-1)
        y=g.gather(2,perm)*sign
        center=y.mean(1)
        b=y.detach().index_select(2,self.core)
        t=b.mean(1)
        q=self.probe(torch.cat([latent.detach().mean(1),t,t.abs(),
                                (b-t[:,None]).square().mean(1)],1))
        if self.point:return center,q,y,b,None,unit
        learned=torch.cat((latent,slow),-1)
        if self.independent:
            learned=learned.detach()
            mobile=mobile.detach()
        mag=self.raw(learned)
        shape=(len(x),4,self.k,64)
        phase=self.turn(mag).reshape(shape).tanh()
        gain=self.growth(mag).reshape(shape)
        a,b=mobile.unsqueeze(2).chunk(2,-1)
        om=2./(1.+phase.square())
        co,si=om-1.,phase*om
        basis=torch.cat(((a*co-b*si)*gain,(b*co+a*si)*gain),-1)
        wave=self.emit(basis)
        extra=self.novel(mag).reshape(len(x),4,self.k,-1)
        change0=wave+.65*extra
        ind=self.inner[None,:,None,:].expand(len(x),-1,self.k,-1)
        factor=sign*combined[:,None]
        delta=change0[:,:,:,-16:].gather(3,ind)*factor[:,:,None]
        delta=delta.mean(1)
        history=None
        if self.past_loss:
            u=change0[:,:,:,:48].reshape(len(x),4,self.k,3,16)
            v=u.gather(4,ind[:,:,:,None].expand(-1,-1,-1,3,-1))*factor[:,:,None,None]
            phi=center.detach().index_select(1,self.past.flatten()).reshape(len(x),3,16)
            history=phi[:,None]+v.mean(1)
        return center,q,y,t[:,None]+delta,history,unit

    def outputs(self,x):
        return self.forecast(x)[:5]

    def forward(self,x):
        p,q,y,z,h,s=self.forecast(x)
        if not self.training:
            return p,q
        parts=[q,y.flatten(1),z.flatten(1)]
        if h is not None:parts.append(h.flatten(1))
        return p,torch.cat([*parts,s],1)


def loss(p,y,q,net):
    c=net.core
    s=q[:,-1:].clamp_min(4.e-7)
    obj=O.loss(p,y,q[:,:646],net)
    target=y.index_select(1,c)
    pred=p.index_select(1,c)
    scaled=root((target-pred)/s,.00002)+.19*root((p-y)/s,.00004)
    weight=.16 if net.reference else .32
    obj+=weight*scaled.mean()
    if net.point:return obj
    z=q[:,646:774].reshape(-1,8,16)
    score=energy(z,target,net.pairs)
    rate=energy(z/s[:,None],target/s,net.pairs)
    if net.past_loss:
        h=q[:,774:-1].reshape(-1,8,3,16)
        a=torch.cat([h,z[:,:,None]],2)
        v=y.index_select(1,net.past.flatten()).reshape(-1,3,16)
        b=torch.cat([v,target[:,None]],1)
        clock=energy(a.flatten(2),b.flatten(1),net.pairs)
        score=.55*score+.45*clock
    return obj+(.11 if net.independent else .23)*(.58*score+.42*rate).mean()


def build(mode,key,data=None):
    return Paths(mode,key,data),loss
