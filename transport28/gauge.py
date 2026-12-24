"""Reflection-resolved estimation of the conditional response under a change of origin."""
import torch
from torch import nn
from . import affine as F
A,C,O,M,V=F.A,F.C,F.O,F.M,F.V


class Gauge(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        self.style=name
        if name=="Low":
            self.coeff=.175
        if name=="Thin":
            self.read=nn.Sequential(nn.Linear(424,320),*(C.Unit(320)for _ in range(3)),
                                    nn.LayerNorm(320),nn.Linear(320,384))
        if name=="Large":
            self.read.insert(4,C.Unit(384))
        self.jet=nn.Linear(84,168,bias=False)
        if name=="Wide":
            self.out=nn.Sequential(nn.Linear(384,1024),nn.SiLU(),nn.Linear(1024,160))

    def probability(self,a):
        s=F.angular(a,self.inverse,self.logdet)
        q=(s[:,1:]-s[:,:1])
        return torch.sigmoid((q-2.)*.24)

    def extract(self,x):
        z,f,g=self.coordinates(x)
        a,b=self.parts.unbind()
        u=z[:,:,:84]
        t=z[:,:,252:253]
        get=lambda v:v[:2].permute(1,0,2).reshape(84,168)
        h=(1.-t)*(u@get(a))+t*(u@get(b))
        tag=self.style
        if tag=="NoBank":
            h=z[:,:,:168]
        if tag=="Debias":
            h=h+.12*self.jet(u)
        y=self.read(torch.cat([z,h],2))
        r=self.out(y)
        views=torch.gather(r,2,self.restore[None].expand(len(x),-1,-1))*f*g[:,None]
        return views,g,y

    def standard(self,x):
        a,r=F.canonical(x)
        p=self.probability(a)
        s=.075
        if self.style=="LowWave":
            s=.056
        if self.style=="Level":
            s=.085-.023*p
        if self.style=="Unit":
            s=.113
        if self.style=="Soft":
            s=.046
        return .5*p+s*a,r/s


def objective(p,y,q,net):
    loss=A.objective(p,y,q,net)
    name=net.style
    if name in ("Pressure","Exposure","Intervention","Emphasis","Time"):
        z=q[:,9:169]
        e=z-y
        r=A.Z.relative(e,y,net)[:,1:]
        if name=="Pressure":
            loss+=.30*r.mean()
        if name=="Exposure":
            loss+=.5*(e.index_select(1,net.core).square().mean(1)+.0004).sqrt().mean()
        if name=="Intervention":
            loss+=.45*r[:,0].mean()
        if name=="Emphasis":
            loss+=1.3*r.mean()
        if name=="Time":
            u=e@net.chart.T
            h=u.view(-1,5,4,2,4)[:,3:,2:]
            loss+=.32*h.square().mean()
    return loss


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Gauge(name,mode,w,d,data),objective
