"""Predict when residuals isolate transmission and when estimates should diffuse.

Group conditioning acts on the inputs to ONE model. All ablations have
a shared bottleneck at each orientation. The crossed arms change either
the estimate of the relevant observed contrasts or the evolution only.
"""
import torch
from torch import nn
from ..h15 import operator,coherence,orbit,reader
from ..h15.source import rms
from ..h17 import ascent,propagation as P
from . import aperture,exchange,advance,boundary


class Dual(P.Path):
    def __init__(self,name,data,kind,h=192,k=48):
        nn.Module.__init__(self)
        self.kind=kind
        g=reader.group(name)
        self.g=g
        plan=reader.geometry(name)
        mat,out,sign=coherence.legs(plan,g)
        self.s=mat.size(1)
        last=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        tensor=ascent.choose(plan,data["fit"])
        delta=aperture.geometry(plan).flatten(0,1).T
        operator.register(self,dict(filter=torch.cat([tensor,delta],1),rate=orbit.rates(plan),
            mat=mat.flatten(0,1).T,mask=mat.abs().sum(2),order=P.mapping(g),central=last,
            output=out,sign=sign))
        self.enc=nn.Linear(5*self.s+42,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(4)])
        self.router=nn.Sequential(nn.Linear(42,80),nn.SiLU(),nn.Linear(80,29))
        self.router[-1].weight.data.mul_(.11)
        self.router[-1].bias.data.zero_()
        if kind=="Free":self.map=P.Free(h)
        elif kind=="Flow":self.map=ascent.Distribution(h,32,"Joint")
        elif kind=="Transfer":self.advance=exchange.Coupled(h,"Joint")
        elif kind=="Rim":self.advance=boundary.Port(h,k,"Joint",plan,g)
        else:
            lab={"Static":"Static","Shallow":"Shallow","Separate":"Separate",
                 "Constant":"Constant","Implicit":"Implicit","Scramble":"Scramble"}
            self.advance=advance.Channel(h,k,lab.get(kind,"Kinetic"))

    def encode(self,z):
        n=len(z)
        a=(z@self.filter).reshape(n,9,-1)
        b,s=P.groups(a)
        u=rms(z@self.rate)
        v=rms(z[:,:8]-z[:,8:16])
        # The station innovation omits the entire station from every
        # retrospective trace used to predict its current reading.
        stat=torch.cat([s[:,:4],u,v],1)
        prop=aperture.probe(z)
        curve=aperture.rates(a[:,4:])
        if self.kind=="NoLocal":curve=curve*0.;prop=prop*0.
        stats=torch.cat([stat,.25*stat.log(),prop,curve],1)
        logit=self.router(stats)
        rho=logit[:,0:1]
        scale=logit[:,1:2]
        gate=logit[:,2:].view(n,3,9).tanh()
        ext,first,last,other,inc,velocity,local,wide,old=b.unbind(1)
        if self.kind=="NoSite":
            ext=ext*0.
            gate=torch.cat([gate[:,:,:1]*0.,gate[:,:,1:]],2)
        if self.kind=="NoLocal":
            inc=inc*0.;velocity=velocity*0.;local=local*0.;wide=wide*0.;old=old*0.
            gate=torch.cat([gate[:,:,:4],gate[:,:,4:]*0.],2)
        if self.kind=="Fixed":
            gate=gate*0.;rho=rho*0.;scale=scale*0.
        w=rho.sigmoid()
        oriented=torch.stack([.67*(first-last)+.4*(w*ext+(1-w)*velocity),
                     .52*(first+last)+w*(.45*other+.3*ext)+.36*(1-w)*local,
                     .67*inc+.26*wide+.19*old+.23*ext],1)
        oriented=oriented+.34*gate@b
        xy=torch.cat([z[:,None],oriented],1)
        y=(xy@self.mat).view(n,4,self.g,self.s).transpose(1,2).flatten(2)
        h=self.enc(torch.cat([y,self.mask.expand(n,-1,-1),stats[:,None].expand(-1,self.g,-1)],2))
        for layer in self.layers:h=layer(h)
        amp=(u+.002).pow(.73)*torch.exp(.73*scale.tanh())
        return ((z,h)if self.kind=="Rim"else h),amp[:,None]

    def decode(self,state,scale,count=0):
        if self.kind=="Rim":return boundary.Rim.decode(self,state,scale,count)
        if self.kind in ("Free","Flow"):return super().decode(state,scale,count)
        return advance.Advance.decode(self,state,scale,count)

def build(name,kind,data):return Dual(name,data,kind)
