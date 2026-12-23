"""Optical time and signed evidence from a partial exterior section.

Only time differences on observed sites contribute to the trace clock.
Local space-time currents are allowed iff two parallel rows are acquired.
Each carrier can move in either direction. Their common phase generator
uses arrival information at the temporal and transverse scales where it
was measured, with a free term for a missing or ambiguous current.
"""
import torch
from torch import nn
from ..h15 import operator,reader
from . import arrival,flux,geometry


def measures(plan,g):
    # Project in the orientation in which the selected front is at 4.
    q=flux.sampling(plan,g)
    # Each consecutive pair of sums/differences is a transverse Haar channel.
    base=torch.tensor([[1,1,1,1,1,1],[1,1,1,-1,-1,-1],[0,1,-1,1,-1,0],
                       [1,-1,1,-1,1,-1]],dtype=torch.float32)
    base=base/base.norm(dim=1,keepdim=True)
    probe=torch.einsum("aj,gjri->gari",base,q)
    # Simultaneous traces are available on a single row in the long plan.
    support=(q[...,3,:].abs().sum((1,2))>0).float()
    return probe.flatten(0,2).T,support


def observed(z,matrix,g):
    # A front temporal difference, a back one, its antipodal value,
    # a midpoint normal derivative, and the prior temporal difference.
    x=(z@matrix).view(len(z),g,4,5)
    a,b,c,n,d=x.unbind(-1)
    mid=(a+b)*.5
    def normed(u,v):
        return 2.*u*v/(u.square()+v.square()+.002)
    signed=-normed(mid,n)
    coherence=normed(a,b)
    # Curve coherence and rate dilation are measured independently in
    # every band. Ratios approach 1 at a vanishing entrance.
    continuity=normed(a,d)
    dilation=.25*((a.square()+.001).log()-(d.square()+.001).log())
    power=.25*(.0001+a.square()+b.square()).log()
    return torch.cat((power,dilation,continuity,normed(a,c),signed,coherence),-1)


class Section(arrival.Arrival):
    """Full-scale fields including a clock inferred only from the exterior."""

    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        plan=reader.geometry(name)
        matrix,support=measures(plan,self.g)
        # Use the less oscillatory mode of each pair as a reference.
        group=(self.basis[0].sign().diff(dim=1)!=0).sum(-1).clamp(max=3)
        wave=self.omega.abs().clamp_min(.025)
        operator.register(self,dict(meter=matrix,have=support,bands=group,
                time0=wave,phase0=self.kappa.T.abs().clamp_min(.02)))
        self.clock=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,6))
        self.clock[-1].weight.data.mul_(.1)
        self.clock[-1].bias.data.zero_()
        # Expand the incident packet and the phase quadrature directly.
        del self.speed
        self.outgoing=nn.Linear(h,2*k)
        self.outgoing.weight.data.mul_(.21)
        self.outgoing.bias.data.zero_()

    def encode(self,z):
        h,v=super().encode(z)
        u=observed(z,self.meter,self.g)
        return (h,u),v

    def factors(self,state):
        h,u=state
        shape=(*h.shape[:2],self.k)
        a=self.wave(h).reshape(*shape,2,2)
        split,rot=self.outgoing(h).reshape(*shape,2).unbind(-1)
        cur=u[:,:,16:20].index_select(-1,self.bands)
        if self.rule=="NoFlux"or self.action=="noflux":
            cur=0.*cur
            u=torch.cat((u[:,:,:16],0.*u[:,:,16:]),2)
        if self.rule=="Invert"or self.action=="invert":cur=-cur
        if self.rule=="Static"or self.action=="static":
            cur,u=cur*0.,u*0.
        logits=self.clock(u)
        local=logits[:,:,2:].index_select(-1,self.bands)
        v,d=logits[:,:,:2].unbind(-1)
        if self.rule=="Shared"or self.action=="shared":local=0.*local
        if self.rule=="Fixed"or self.action=="fixed":v,d,local=0.*v,0.*d,0.*local
        # Inferred variation in the clock shifts all modes on a common
        # scale. The normal phase has a distinct estimator of slowness.
        scale=1.+.29*(v[:,:,None]+.55*local).tanh()
        pace=1.+.23*d.tanh()
        shift=self.step.tanh()
        w=self.time0*(1.+.45*shift[:,2])*scale
        phase=self.phase0*(1.+.36*shift[:,:2].T)
        phase=phase*pace[:,:,None,None]
        if self.rule=="Flat"or self.action=="flat":phase=phase*0.
        if self.action=="reverse":phase=-phase
        split=split+.87*cur*self.have[None,:,None]
        if self.rule=="Even"or self.action=="even":split=split*0.
        if self.rule=="Separate"or self.action=="separate":rot=rot*0.
        s=rot.tanh()
        alpha=(1.-s*s)/(1.+s*s)
        beta=2.*s/(1.+s*s)
        q,r=a.unbind(-2)
        aa=q*alpha.unsqueeze(-1)+r*beta.unsqueeze(-1)
        bb=r*alpha.unsqueeze(-1)-q*beta.unsqueeze(-1)
        return torch.stack((aa,bb),-3),phase,w,split.tanh(),alpha,beta
