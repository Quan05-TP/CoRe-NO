"""Conditional law of future increments with pathwise uncertainty.

A scenario shares an initial velocity and all posterior weights across
receivers. Its wave, drift and dissipation law stays fixed throughout
the hole. Fit the scenario distribution by the multivariate energy
score. The primary decision approximates the conditional geometric
median of the propagated paths at the central region.
"""
import torch
from torch import nn
from ..h15.source import rms
from . import symbol


def energy(paths,w,target,eta=.5):
    # Shapes [B,J,L], [B,J], [B,L]. The unit is determined by the input.
    err=rms(paths-target[:,None]).squeeze(-1)
    dist=rms(paths[:,:,None]-paths[:,None]).squeeze(-1)
    spread=(dist*w[:,None]*w[:,:,None]).sum((-1,-2))
    return (err*w).sum(-1)-eta*spread


def combine(q,w):
    return (q*w[...,None]).sum(1)


def median(q,w,steps=5,eps=.018):
    # A single choice of barycentric coordinates across the field.
    # Smooth the Euclidean metric to avoid singular fixed points.
    p=w
    for _ in range(steps):
        v=combine(q,p)
        u=((q-v[:,None]).square().mean(-1)+eps**2).rsqrt()
        p=w*u
        p=p/p.sum(-1,keepdim=True)
    return p


class Scenarios(symbol.Symbol):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        self.shifts=nn.Linear(h,k*4*4)
        self.shifts.weight.data.mul_(.045)
        self.shifts.bias.data.zero_()
        self.temperature=nn.Parameter(torch.tensor(.25))

    def candidate(self,h,scale,full):
        c,_=self.condition(h)
        # One simplex across the aperture; each hypothesis concerns an
        # entire field. Orientation-specific rotations re-index a single
        # law, not independently sampled laws per cell or time step.
        logits=self.weights(h).mean(1)
        w=(logits*(1.+.62*self.temperature.tanh())).softmax(-1)
        if self.rule=="Equal"or self.action=="equal":w=0.*w+.25
        if self.action=="switch":w=w.roll(2,1)
        b,g=h.shape[:2]
        add=self.shifts(h).view(b,g,self.choices,4*self.k)
        if self.rule!="Free"or self.action=="tied":add=0.*add
        v=c.flatten(2)[:,:,None]+add
        base=self.dictionary().view(self.choices,-1,500)
        take=base if full else base[:,:,self.central]
        paths=(v.permute(2,0,1,3).reshape(self.choices,b*g,-1)@take)
        paths=paths.reshape(self.choices,b,g,-1).permute(1,2,0,3)
        ids=self.order if full else self.output
        paths=paths.gather(3,ids[None,:,None,:].expand(b,-1,self.choices,-1))
        paths=paths*self.sign[None,:,None,None]*scale.unsqueeze(-1)
        return paths,w

    def infer(self,h,scale,full):
        paths,w=self.candidate(h,scale,full)
        allpaths=paths.mean(1)
        center=allpaths[:,:,self.central]if full else allpaths
        p=median(center,w)
        if self.rule=="Mean"or self.action=="mean":p=w
        if self.action=="hard":p=nn.functional.one_hot(w.argmax(-1),self.choices).to(w.dtype)
        if self.action=="zero":p=p*0.
        parts=(paths*p[:,None,:,None]).sum(2)
        return parts,allpaths,w,p

    def decode(self,state,scale,count=0):
        parts,_,_,_=self.infer(state,scale,bool(count))
        mid=parts[:,:,self.central]if count else parts
        return mid.mean(1),mid,parts[-count:].mean(1)if count else None

    def observed(self,z):
        _,a,w,_=self.infer(*self.encode(z),False)
        return a,w

    def learning(self,z,y,count):
        h,s=self.encode(z)
        a,q,w,p=self.infer(h,s,True)
        v=a.mean(1)
        truth=y[-count:,16:516]
        eta=0. if self.rule=="Attract"else .5
        value=energy(q[:,:,self.central],w,y[:,:16],eta)
        # Restrict normalization to functions of x. Dependence on y
        # would tilt the proper scoring rule towards small responses.
        loss=(value/(.22+s.flatten())).mean()
        full=energy(q[-count:],w[-count:],truth,eta)
        loss=loss+.47*(full/(.22+s[-count:].flatten())).mean()
        if self.rule=="Point":loss=0.*loss
        return v,.69*loss
