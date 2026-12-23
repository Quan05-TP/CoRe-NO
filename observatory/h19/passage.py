"""A transported scale frame and a coherent distribution of wave paths.

A trace specifies two travelling eigenchannels. Their orthogonal frame
can turn while crossing the missing region, so two successive segments
can have different input and output modes. Unresolved phase accumulates
on a whole path. The conditional mean uses its characteristic function.
"""
import math
import torch
from torch import nn
from . import arrival


def frame(c,s,r):
    a,b=r.unbind(2)
    return torch.stack((c*a-s*b,s*a+c*b),2)


def damping(stdev,d,reset=False):
    # Resetting phase every cell replaces a single fixed random slope
    # by iid slopes. At integer distances both paths have the same
    # per-step variance, but the total phase variance differs.
    return (-.5*stdev[...,None].square()*(d.abs() if reset else d.square())).exp()


class Passage(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        self.constant_rate=kind!="Joint"
        self.incidence=nn.Linear(h,2*k)
        self.incidence.weight.data.mul_(.15)
        self.incidence.bias.data.zero_()
        self.walk=nn.Parameter(.06*torch.sin(torch.arange(k)*2.41))

    def transport(self,h,depth):
        a,k,w,r,c,s=self.factors(h)
        if self.rule=="Even"or self.action=="even":r=0.*r
        if self.action=="enter":r=1.+0.*r
        rate,band=self.incidence(h).reshape(*r.shape,2).unbind(-1)
        if self.rule=="Static"or self.action=="static":
            rate,band=0.*rate,0.*band
        change=.19*rate.tanh()+.16*self.walk.tanh()
        if self.rule in ("Rigid","Separate")or self.action in ("rigid","separate"):
            change=0.*change
        if self.action=="counter":change=-change
        # Differential dephasing is represented in the latent frame.
        sigma=.32*torch.sigmoid(band-1.45)
        if self.rule=="Sharp"or self.action=="sharp":sigma=0.*sigma
        if self.rule=="Flat"or self.action=="flat":
            sigma,change=0.*sigma,0.*change
        energy=damping(sigma,depth,self.rule=="Reset"or self.action=="reset")
        u=change[...,None]*depth
        cc,ss=u.cos(),u.sin()
        dest_c=cc*c[...,None]-ss*s[...,None]
        dest_s=cc*s[...,None]+ss*c[...,None]
        return a,k,w,r,dest_c*energy,dest_s*energy

    def propagation(self,h,time=None,depth=None):
        if time is None:time=self.times
        if depth is None:depth=self.depths
        a,k,w,r,ca,sa=self.transport(h,depth)
        # Average the derivative of each path over a frame. The latent
        # frame depends on distance only. Temporal integration is exact.
        z=w[...,None]*time
        if self.rule=="Frozen"or self.action=="frozen":z=z*0.
        m=torch.sinc(w*(.5/math.pi))[...,None]
        c=(z.cos()*m).unsqueeze(-3)
        s=(z.sin()*m).unsqueeze(-3)
        p,q=a.unbind(-1)
        real=p[...,None]*c-q[...,None]*s
        imag=p[...,None]*s+q[...,None]*c
        phase=k[...,None]*depth
        A=phase.cos().unsqueeze(-2)
        B=(phase.sin()*r.unsqueeze(-2).unsqueeze(-1)).unsqueeze(-2)
        response=real[...,None]*A+imag[...,None]*B
        return frame(ca.unsqueeze(-2),sa.unsqueeze(-2),response)
