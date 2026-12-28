"""Move learned local wave components from a measured front to a target.

Each chart estimates signed complex amplitudes at its first valid front
and conditions the wave vectors on even statistics of its observations.
Translation along disjoint intervals composes by complex multiplication.
No dispersion equation, field identifier or wave speed is provided.
"""
import math
import torch
from torch import nn
from .frames import bands
from .operator import Reach, dense, Update
from .flow import correlation

NAMES=("Transport","NoRotation","FixedWaves","NoCarrier","IndependentHead",
       "NoOffset","DirectCarrier","Diffuse","Twice","LocalFrame",
       "BlindTransport","EvenTransport","EqualTransport","EndTransport")


def spatial_phase(points,normal,tangent,origin):
    # points = [16,2], origin = [B,G,1], wave numbers = [B,G,M].
    return ((points[:,0]-origin[...,None])*normal[...,None]+
             points[:,1]*tangent[...,None])


def propagate(amp,phase):
    """Real part of sum_j a_j exp(i phase_j)."""
    re,im=amp.unbind(-1)
    return re@phase.cos()-im@phase.sin()


class Transport(Reach):
    def __init__(self,variant="Transport",d=192,n=16):
        super().__init__("SingleHead",d)
        self.variant=variant
        self.n=n
        self.evidence=nn.Linear(64,d,bias=False)
        self.update=Update(d)
        # Components are learned in a local frame. Zero frequency is
        # represented separately by the direct channel.
        angles=torch.arange(n)*math.pi*(3.-math.sqrt(5))
        freq=torch.logspace(-1.,.16,n)
        self.register_buffer("prior",torch.stack([freq*angles.cos(),freq*angles.sin()],-1))
        self.wave=dense(d+79,128,n*3)
        self.strength=nn.Linear(d,6*n,bias=False)
        self.pulse=nn.Linear(d,6*n,bias=False)
        self.mix=dense(d,96,3*n)
        self.readout=nn.Linear(2*n,16,bias=False)
        self.residual=dense(2*d+4,96,9)
        if variant=="EvenTransport":self.kind="EnergyOnly"

    def extension(self,w,a,h,meta):
        k=self.variant
        n=self.n
        u=self.wave(torch.cat((h,meta),-1)).reshape(len(w),8,n,3)
        # The origin of each measured front, relative to the target center.
        # Some slots can be missing for 15 x 5 samples. Use the mean x of
        # the available first row, and fall back to zero if all are missing.
        m=meta[:,:,50:54]
        offset=(meta[:,:,:8:2]*m).sum(-1,True)*16./m.sum(-1,True).clamp_min(1.)
        if k in ("NoOffset","BlindTransport"):
            offset=offset*0.
        gain=self.mix(h).tanh().reshape(len(w),8,3,n,1)
        front=self.pulse(a).view(len(w),8,3,n,2)
        body=self.strength(w).view_as(front)
        amp=body+front*(1.+gain)
        if k=="LocalFrame":amp=front*(1.+gain)+body*0.
        shift=u[...,:2].tanh()*.38
        if k=="FixedWaves":shift=shift*0.
        wave=self.prior+shift
        decay=(u[...,2]-.8).sigmoid()
        # Complex phase drift and loss of coherence over the gap.
        dist=offset.abs().clamp_min(1.)
        theta=spatial_phase(self.public.core,*wave.unbind(-1),offset)
        attenuation=(-.09*dist*decay).exp()
        amp=amp*attenuation[:,:,None,:,None]
        if k=="NoRotation":theta=theta*0.+spatial_phase(
            self.public.core,*self.prior.unbind(-1),offset*0.)
        if k=="Diffuse":theta=theta*0.+spatial_phase(
            self.public.core,*wave.unbind(-1),offset*0.)
        y=propagate(amp,theta)/n**.5
        direct=self.readout(amp.flatten(-2))
        if k=="IndependentHead":return direct+0.*y
        if k=="NoCarrier":return (y+direct)*0.
        return y+direct*0.

    def estimate(self,packet,valid=None):
        k=self.variant
        p=self.public
        z,m,code,time,scale=p(packet,valid,k=="EndTransport")
        v,meta,edge,line=p.orient(z,m,code,time)
        raw=v.reshape(len(v),8,9,25)[...,:24].reshape(len(v),8,9,4,6)
        corr=correlation(raw).flatten(2)
        if k=="BlindTransport":
            meta=torch.cat([meta[:,:,:50]*0.,meta[:,:,50:]],2)
        x=self.raw(torch.cat([v,edge],2))
        a=self.line(line)
        prod=a.square().log1p() if self.kind=="EnergyOnly" else (x*a).asinh()
        h=self.state(torch.cat([x.square().log1p(),prod,meta],2))+self.evidence(corr)
        w,h=self.first(x,h,self.kind)
        w,h=self.second(w,h,self.kind)
        w,h=self.update(w,h,self.kind)
        moved=self.extension(w,a,h,meta)
        ref=(self.free(w)+self.local(a*(1.+h.tanh()))).view_as(moved)
        if k=="DirectCarrier":ref=0.*ref
        y=p.undo(ref+.42*moved)
        scores=p.undo(self.score(h).view_as(y))
        if k=="EqualTransport":scores=0.*scores
        out=(scores.softmax(1)*y).sum(1)
        state=torch.cat([h.mean(1),h.square().mean(1).log1p()],1)
        # Let uncertain frequency groups attenuate separately. Match the
        # activation budget of the corresponding nonpropagating control.
        w=self.residual(torch.cat([state,time],1)).reshape(len(v),3,3)
        low,mid,high=w.tanh().chunk(3,-1)
        band=torch.cat([low,mid.expand(-1,-1,2),high.expand(-1,-1,13)],2)
        if k=="Twice":band=band*0.
        result=((out@p.unit)*(1.+band))@p.unit.T
        with torch.no_grad():
            scatter=bands(y-result[:,None],p.unit).mean(1)
            aux=torch.cat([scatter.flatten(1),bands(result,p.unit).flatten(1)],1).log1p()
            diagnostic=torch.cat([state,aux],1)
        return result,scale,self.error(diagnostic).view(len(v),3,3,3)
