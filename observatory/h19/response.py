"""Predict a response by reinterpreting and revising a previously inferable field."""
import torch
from torch import nn
from ..h15 import operator,reader
from ..h15.source import rms
from ..h18 import blend
from . import evidence,geometry


class Response(blend.Dual):
    """The signed subspace has a common orientation in the frame of the sensor array."""
    def __init__(self,name,kind,data,h=192,k=96):
        super().__init__(name,data,"Free",h)
        del self.map
        self.rule=kind
        self.action=None
        self.k=k
        bank=evidence.summary(data,reader.geometry(name),k,kind)
        # Oriented coefficient -> physical space -> observation basis.
        # rows of V are orthonormal over 5 x 10 x 10. The rotated spaces
        # need not coincide. Project a shared situated prediction into V.
        V=bank["dictionary"]
        bank["rotation"]=(V[:,self.order].permute(1,0,2)@V.T)*self.sign[:,None,None]
        operator.register(self,bank)
        self.projection=nn.Linear(h,k)
        self.mix=nn.Sequential(nn.Linear(3*k+h+4,h),nn.SiLU(),nn.Linear(h,3*k))
        for m in (self.projection,self.mix[-1]):
            m.weight.data.mul_(.17)
            m.bias.data.zero_()
        self.adjust=nn.Sequential(nn.Linear(2*75+4,80),nn.SiLU(),nn.Linear(80,h))
        self.adjust[-1].weight.data.mul_(.25)
        self.adjust[-1].bias.data.zero_()

    def encode(self,z):
        h,s=super().encode(z)
        know=z@self.known
        innovation=z-know
        parts=(z@self.project).view(len(z),2,self.k)
        a,b=parts.unbind(1)
        if self.rule=="Single":a,b=a+b,torch.zeros_like(b)
        if self.rule=="Blind":a,b=0.*a,0.*b
        v=torch.cat([rms(a),rms(b),rms(know),rms(innovation)],1)
        f=torch.cat([know/(rms(know)+.01),innovation/(rms(innovation)+.01),.21*v.log()],1)
        if self.rule in ("Single","Blind"):f=f*0.
        c=self.projection(h)
        raw=(c.transpose(0,1)@self.rotation).mean(0)
        shared=h.mean(1)+self.adjust(f)
        l=self.mix(torch.cat([shared,raw,a,b,.21*v.log()],1))
        gain,shift,add=l.chunk(3,1)
        # A signed correction in the same subspace can cancel the inherited response.
        g=.42+.72*gain.tanh()
        w=.42+.72*shift.tanh()
        if self.rule=="NoEarly" or self.action=="no_early":g=g*0.
        if self.rule=="NoNew" or self.action=="no_new":w=w*0.
        if self.rule=="Tied":w=g
        if self.rule=="Linear":raw,add=0.*raw,0.*add
        if self.action=="linear":raw,add=0.*raw,0.*add
        coeff=raw+.38*add+g*a+w*b
        return (coeff,c),s

    def decode(self,state,scale,count=0):
        a,c=state
        y=(a@self.dictionary[:,self.central])*scale[:,0]
        raw=(c.transpose(0,1)@self.rotation).transpose(0,1)
        offset=(a-raw.mean(1))[:,None]
        parts=((raw+offset)@self.dictionary[:,self.central])*scale
        field=None
        if count:field=(a[-count:]@self.dictionary)*scale[-count:,0]
        return y,parts,field


def build(name,arm,data):
    label,kind=arm.split(".")
    if label=="Law":
        from .law import Law
        return Law(name,kind,data)
    if label=="Shelf":
        from .shelf import Shelf
        return Shelf(name,kind,data)
    if label=="Section":
        from .section import Section
        return Section(name,kind,data)
    if label=="Partition":
        from .partition import Partition
        return Partition(name,kind,data)
    if label=="Passage":
        from .passage import Passage
        return Passage(name,kind,data)
    if label=="Meridian":
        from .meridian import Meridian
        return Meridian(name,kind,data)
    if label=="Ray":
        from .ray import Ray
        return Ray(name,kind,data)
    if label=="Symbol":
        from .symbol import Symbol
        return Symbol(name,kind,data)
    if label=="Scenarios":
        from .scenarios import Scenarios
        return Scenarios(name,kind,data)
    if label=="Fiber":
        from .fiber import Fiber
        return Fiber(name,kind,data)
    if label=="Caustic":
        from .caustic import Caustic
        return Caustic(name,kind,data)
    if label=="Shelter":
        from .shelter import Shelter
        return Shelter(name,kind,data)
    if label=="Nested":
        from .nested import Nested
        return Nested(name,kind,data)
    if label=="Bridge":
        from .bridge import Bridge
        return Bridge(name,kind,data)
    if label=="Response":return Response(name,kind,data)
    if label=="Match":
        from .matched import Matched
        return Matched(name,kind,data)
    if label=="Gate":
        from .clocked import Clocked
        return Clocked(name,kind,data)
    if label=="Arrival":
        from .arrival import Arrival
        return Arrival(name,kind,data)
    raise ValueError(arm)
