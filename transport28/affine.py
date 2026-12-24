"""Separate the choice of reporting units from the observable dynamics.

The only inputs to the router are the relative positions and relative
levels of a *single* exterior history. The source covariance matrices
are sample moments on training inputs, fitted once.
"""
import torch
from response26 import observer as V
A,C,O,M = V.A,V.C,V.O,V.M


def canonical(x):
    z=x-x[:,:1]
    d=z-z.mean(1,keepdim=True)
    r=d.square().mean(1,keepdim=True).sqrt()
    return d/torch.where(r>0.,r,torch.ones_like(r)),r


@torch.no_grad()
def priors(data,eps=.001):
    if data is None:
        return torch.zeros(2,75,75),torch.zeros(2)
    mom=[]
    ns=[]
    for group in data:
        n=0
        q=torch.zeros((75,75),dtype=torch.double,device=group.device)
        for raw in group[:98304].split(8192):
            z=canonical(raw.flatten(0,1)[:,:75].double())[0]
            n+=len(z)
            q.add_(z.T@z)
        ns.append(n)
        mom.append(q/n)
    eye=torch.eye(75,device=q.device,dtype=q.dtype)
    c=torch.stack(((mom[0]+mom[1])*.5,mom[2]))+eye*eps
    return torch.linalg.inv(c).float(),torch.logdet(c).float()


def angular(a,inv,det):
    f=inv.transpose(0,1).reshape(75,150)
    energy=((a@f).reshape(-1,2,75)*a[:,None]).sum(2)
    return -.5*(det+74.*energy.clamp_min(1.e-7).log())


class Model(V.Observer):
    def __init__(self,name,mode,w,d,data):
        super().__init__("Flow",mode,w,d,data)
        self.variant=name
        inv,det=priors(data)
        self.register_buffer("inverse",inv)
        self.register_buffer("logdet",det)

    def probability(self,a):
        score=angular(a,self.inverse,self.logdet)
        gap=score[:,1:]-score[:,:1]
        if self.variant=="Blind":
            return gap*0.
        if self.variant=="Hard":
            return (gap>0).to(gap)
        return torch.sigmoid(.2*gap)

    def standard(self,x):
        a,r=canonical(x)
        p=self.probability(a)
        scale=.075
        return .5*p+scale*a,r/scale

    def bridge(self,x):
        return super().bridge(.075*canonical(x)[0])

    def details(self,x):
        u,mult=self.standard(x)
        p,q,m,v,w,l,a,t,r=super().details(u)
        return p*mult,q,m*mult,v*mult[:,None],w,l,(a*mult).clamp_min(1.e-7),t,r*mult


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Model(name,mode,w,d,data),A.objective
