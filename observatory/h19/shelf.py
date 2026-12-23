"""Retarded and advanced paths on a common elastic response bank.

The bank spans changes, including spatial and temporal reversals of the
same latent path. Phase is fixed once per fit for all crossing distances.
Its amplitudes, sign of flux and degree of inter-scale coupling are
inferred from each exterior trace. Unmodeled responses need not obey the
propagation law. They have an independently parameterized direct map.
"""
import math
import torch
from torch import nn
from ..h15 import operator,reader
from ..h17 import ascent,propagation as P


def frames(k=64):
    q,f=P.harmonics(k)
    j=torch.arange(k)
    # Long clocks emerge on slow changes. Reserve two distinct ladders.
    v=.36+.64*((.191+.68*j)%1.)
    t=torch.where(j%4==0,.03+.20*v,torch.where(j%4==1,.28+.41*v,.64+1.28*v))
    sign=torch.where((j//8)%2==0,1.,-1.)
    dct=torch.cos((math.pi/10.)*q[:,:,None]*(.5+torch.arange(10)))
    return dict(rate0=t,tangent=dct,f0=f[:,:2].abs(),dx=torch.arange(10)+1.,
                horizon=P.locations().reshape(5,100,3)[:,0,0],way=sign)


class Rails(nn.Module):
    def __init__(self,h,kind,k):
        super().__init__()
        self.kind=kind
        self.action=None
        self.k=k
        operator.register(self,frames(k))
        self.shift=nn.Parameter(torch.zeros(k,3))
        self.angle=nn.Parameter(torch.zeros(k))
        self.dissipation=nn.Parameter(torch.zeros(k,2))
        self.drive=nn.Linear(h,6*k)
        self.drive.weight.data.mul_(.24)
        self.drive.bias.data.zero_()
        self.head=P.Free(h)

    def transform(self):
        m=self.shift.tanh()
        w=self.rate0*(1.+.58*m[:,2])
        b=self.f0*(1.+.48*m[:,:2])
        a=self.angle+.31
        decay=torch.nn.functional.softplus(self.dissipation-2.35)
        if self.kind=="Still"or self.action=="still":w=w*0.
        if self.kind=="Flat"or self.action=="flat":b=b*0.
        if self.kind=="Separate"or self.action=="separate":a=0.*a
        if self.kind=="NoLoss"or self.action=="noloss":decay=decay*0.
        if self.kind=="Reverse"or self.action=="reverse":b=-b
        # A depth-independent similarity transform couples the two
        # transverse oscillations. Each propagates compositionally on
        # its own characteristic with a non-growing amplitude.
        lo,hi=self.tangent.unbind(1)
        cs,sn=a.cos()[:,None],a.sin()[:,None]
        comb=torch.stack([cs*lo+sn*hi,cs*hi-sn*lo],1)
        amp=torch.exp(-decay[:,:,None]*self.dx)
        theta=w[:,None]*self.horizon
        phi=self.way[:,None,None]*b[:,:,None]*self.dx
        return comb,amp,theta,phi

    def waves(self):
        q,amp,t,d=self.transform()
        scale=.30/math.sqrt(self.k)
        c,s=t.cos(),t.sin()
        core=torch.stack([c,-s,s,c],1)
        upright=amp*d.cos()
        signed=amp*d.sin()
        basis=torch.stack([upright,upright,signed,signed],2)
        wave=core[:,None,:,:,None]*basis[:,:,:,None]
        return (wave[...,None,:]*q[:,:,None,None,:,None]).reshape(-1,500)*scale

    def coefficients(self,h):
        x,y,p=self.drive(h).view(*h.shape[:2],self.k,2,3).unbind(-1)
        p=p.tanh()
        if self.kind=="Even"or self.action=="even":p=p*0.
        if self.kind=="OneWay"or self.action=="oneway":p=p*0.+1.
        c=torch.stack((x,y,x*p,y*p),-1).flatten(2)
        direct=self.head.coefficients(h)
        d=self.waves()
        if self.kind=="Pure"or self.action=="pure":direct=direct*0.
        if self.kind=="Direct"or self.action=="direct":c=c*0.
        return direct+c@d

    def dictionary(self):
        return None


class Shelf(ascent.Flow):
    def __init__(self,name,kind,data,h=192,k=64):
        plan=reader.geometry(name)
        super().__init__(plan,data["fit"],reader.group(name),"Free",h)
        self.map=Rails(h,kind,k)
        self.rule=kind
        self.action=None
    def decode(self,state,gain,count=0):
        self.map.action=self.action
        return super().decode(state,gain,count)
