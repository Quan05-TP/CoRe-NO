"""A trace-conditioned mixture of commuting transport generators.

Each law has a wave speed, signed drift, and diffusivity in saved units.
On one rotated pair of spatial channels its symbol is
    lambda = -D * K^2 + i * (c * K + u * k),  K^2 = k^2 + q^2
for normal number k and transverse eigenvalue q. The coefficients of
the initial velocity field are shared across candidate laws. Evolution
is applied before averaging over an exterior posterior. Law selection
is fixed across space and time, including the four earlier increments.
"""
import math
import torch
from torch import nn
from ..h15 import operator
from ..h17 import propagation as P
from . import arrival


def advance(t,rate,fade):
    a=rate[...,None]*t
    decay=(-fade[...,None]*t).exp()
    return torch.stack((a.cos()*decay,a.sin()*decay),-1)


def window(t,rate,fade):
    # Two-point Gauss integration of velocity over a unit frame.
    # Evaluate the frame relative to time -4, the first hidden state.
    p=math.sqrt(1./12.)
    return .5*(advance(t+4.-p,rate,fade)+advance(t+4.+p,rate,fade))


def tensor(k,q,c,u,D):
    K2=k.square()+q.square()
    return c[:,None,None]*(K2+.000001).sqrt()+u[:,None,None]*k,D[:,None,None]*K2


def transform(a,b,angle):
    c,s=angle.cos(),angle.sin()
    return c*a+s*b,c*b-s*a


class Symbol(arrival.Arrival):
    """Learn the latent law from observations, without medium indicators."""
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,kind,data,h,k)
        del self.speed,self.step
        self.choices=4
        self.weights=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,self.choices))
        self.weights[-1].weight.data.mul_(.31)
        self.weights[-1].bias.data.zero_()
        self.laws=nn.Parameter(torch.zeros(self.choices,3))
        self.move=nn.Parameter(torch.zeros(2,k))
        self.spin=nn.Parameter(torch.linspace(-.21,.21,k))
        tang,_=P.harmonics(k)
        operator.register(self,dict(tangent=tang.T*(math.pi/10.),
                    speed0=torch.tensor([.73,.34,.05,.012]),
                    current0=torch.tensor([0.,.05,-.29,.082]),
                    viscosity0=torch.tensor([.001,.005,.019,.053])))
        if kind=="Untied":
            self.untie=nn.Parameter(torch.zeros(self.choices,2,k))

    def law(self):
        dc,du,dD=self.laws.tanh().unbind(1)
        c=self.speed0*(1.+.52*dc)
        u=self.current0+.21*du
        D=self.viscosity0*(1.+.89*dD)
        if self.rule=="Wave"or self.action=="wave":u,D=0.*u,0.*D
        if self.rule=="Drift"or self.action=="drift":c=0.*c
        if self.rule=="Dry"or self.action=="dry":D=0.*D
        k=self.kappa.T+.42*self.move.tanh()
        rate,fade=tensor(k,self.tangent,c,u,D)
        if self.rule=="Untied":rate=rate+.68*self.untie.tanh()
        if self.action=="misalign":rate=rate.roll(1,-1)
        if self.rule=="Frozen"or self.action=="frozen":rate=0.*rate
        return k,rate,fade

    def prop(self,time,depth):
        k,rate,fade=self.law()
        if self.rule=="Flat"or self.action=="flat":k=k*0.
        if self.action=="reverse":k=-k
        timeop=window(time,rate,fade)
        angle=k[...,None]*depth
        c,s=angle.cos(),angle.sin()
        x,y=timeop.unbind(-1)
        a=x[...,None]*c[...,None,:]+y[...,None]*s[...,None,:]
        b=x[...,None]*s[...,None,:]-y[...,None]*c[...,None,:]
        return torch.stack([a,b],3)

    def frame(self):
        m=self.spin
        if self.rule=="Separate"or self.action=="separate":m=m*0.
        return m

    def dictionary(self):
        # Each row now refers to an eigenvector in the rotated frame.
        d=self.prop(self.times,self.depths)
        u,v=self.basis.unbind(0)
        basis=torch.stack(transform(u,v,self.frame()[:,None]))
        # [law,scale,k,quadrature,time,transverse,depth]
        f=d.unsqueeze(-2)*basis[None,:,:,None,None,:,None]
        return f.reshape(-1,500)/math.sqrt(self.k)

    def condition(self,h):
        b,g=h.shape[:2]
        a=self.wave(h).view(b,g,self.k,2,2)
        x,y=a.unbind(-2)
        coeff=torch.stack(transform(x,y,self.frame()[:,None]),2)
        logits=self.weights(h)
        if self.rule=="Shared"or self.action=="shared":logits=logits.mean(1,keepdim=True)
        if self.rule=="Equal"or self.action=="equal":logits=logits*0.
        if self.action=="switch":logits=logits.roll(2,-1)
        p=logits.softmax(-1)
        return coeff,p

    def decode(self,h,scale,count=0):
        c,p=self.condition(h)
        v=(c.unsqueeze(2)*p[...,None,None,None]).flatten(2)
        d=self.dictionary()
        signed=scale*self.sign[None,:,None]
        y=v@d[:,self.central]
        parts=y.gather(2,self.output.expand(len(v),-1,-1))*signed
        aux=None
        if count:
            f=v[-count:]@d
            aux=(f.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        return parts.mean(1),parts,aux
