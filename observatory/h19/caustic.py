"""A single uncertain wave number propagates in space AND in time.

Within a narrow band d(omega)/d(k) is a group velocity. Each path
draws one Gaussian perturbation of the spatial frequency. It changes
the temporal frequency coherently. The uncertainty follows the ray,
so its attenuation is smallest on a translating front. The four
conditional probabilities per eigenmode jointly describe the
direction of propagation and two possible coherence lengths.
"""
import math
import torch
from torch import nn
from ..h15 import operator
from . import arrival,symbol


def envelope(d,t,speed,sigma,kind="Joint"):
    # Inputs broadcast to [2 signs, 2 bandwidths, 2 modes, k, time, depth].
    if kind=="Static":speed=speed*0.
    if kind=="Shuffled":speed=speed.roll(1,-3)
    if kind=="Counter":speed=-speed
    shift=speed*t
    spread=(d-shift).square()
    if kind=="Independent":spread=d.square()+shift.square()
    if kind=="Sharp":sigma=0.*sigma
    return (-.5*sigma.square()*spread).exp()


class Caustic(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        del self.speed
        self.gates=nn.Linear(h,2*k*4)
        self.gates.weight.data.mul_(.25)
        self.gates.bias.data.zero_()
        self.spin=nn.Parameter(torch.linspace(-.35,.35,k))
        self.motion=nn.Parameter(torch.zeros(2,k))
        self.length=nn.Parameter(torch.zeros(2,k))
        # Velocity initialization is not given a task label. The
        # carrier wave number can have either sign.
        init=(self.omega*self.kappa.T/(.15+self.kappa.T.square())).clamp(-1.25,1.25)
        operator.register(self,dict(group0=init,signs=torch.tensor([1.,-1.]),
                           widths=torch.tensor([.035,.31])))

    def params(self):
        move=self.step.tanh()
        k=self.kappa.T+.39*move[:,:2].T
        w=self.omega+.27*move[:,2]
        velocity=self.group0+.82*self.motion.tanh()
        band=self.widths[:,None,None]*(1.+.73*self.length.tanh())
        spin=self.spin
        if self.rule=="Flat"or self.action=="flat":k=k*0.
        if self.rule=="Frozen"or self.action=="frozen":w,velocity=w*0.,velocity*0.
        if self.rule=="Separate"or self.action=="separate":spin=spin*0.
        return k,w,velocity,band,spin

    def pulse(self,t,d):
        k,w,v,s,_=self.params()
        x=self.signs[:,None,None,None,None,None]*d
        if self.action=="reverse"or self.rule=="Reverse":x=-x
        mode={"static":"Static","counter":"Counter","independent":"Independent",
              "sharp":"Sharp","shuffled":"Shuffled"}.get(self.action,self.rule)
        if self.rule=="Flat"or self.action=="flat":mode="Sharp"
        scale=envelope(x,t,v[...,None,None],s[...,None,None],mode)
        phi=k[...,None,None]*x-w[...,None,None]*t
        return torch.stack([phi.cos()*scale,phi.sin()*scale],4)

    def dictionary(self):
        t=self.times[:,None]
        step=math.sqrt(1./12.)
        w=.5*(self.pulse(t-step,self.depths)+self.pulse(t+step,self.depths))
        angle=self.params()[-1][:,None]
        a,b=self.basis.unbind(0)
        q=torch.stack(symbol.transform(a,b,angle))
        # [direction,width,channel,k,quadrature,time,tangent,depth]
        return (w.unsqueeze(-2)*q[:,:,None,None,:,None]).reshape(-1,500)/math.sqrt(self.k)

    def condition(self,h):
        b,g=h.shape[:2]
        logits=self.gates(h).view(b,g,2,self.k,4)
        if self.rule=="Constant"or self.action=="constant":logits=logits*0.+self.gates.bias.view(2,self.k,4)
        if self.rule=="Equal"or self.action=="equal":logits=logits*0.
        p=logits.softmax(-1).view(b,g,2,self.k,2,2)
        if self.rule=="Even"or self.action=="even":p=(p+p.flip(-2))*.5
        if self.rule=="Uniform"or self.action=="uniform":p=(p+p.flip(-1))*.5
        if self.action=="swap":p=p.flip(-1)
        a,b=self.wave(h).reshape(*h.shape[:2],self.k,2,2).unbind(-2)
        coeff=torch.stack(symbol.transform(a,b,self.params()[-1][:,None]),2)
        return coeff,p.permute(0,1,4,5,2,3)

    def decode(self,h,scale,count=0):
        u,p=self.condition(h)
        coeff=(p[...,None]*u[:,:,None,None]).flatten(2)
        matrix=self.dictionary()
        sign=scale*self.sign[None,:,None]
        pred=coeff@matrix[:,self.central]
        parts=pred.gather(2,self.output.expand(len(h),-1,-1))*sign
        aux=None
        if count:
            f=coeff[-count:]@matrix
            aux=(f.gather(2,self.order.expand(count,-1,-1))*sign[-count:]).mean(1)
        return parts.mean(1),parts,aux
