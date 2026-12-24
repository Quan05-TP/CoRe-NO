"""Separate first and mixed second response from a learned low-rank transport.

All observations are transformed as a single site-time vector. The affine
action is exact for a fixed mixture. The derivative of the mixture is
also supervised, through the four outputs, without an extra derivative
pass or observing any companion at prediction time.
"""
import torch
from torch import nn
from . import tangent as K
A,F,O,M,C,J=K.A,K.F,K.O,K.M,K.C,K.J
TYPES=("Signed","Kernel","Linear","Cut","Smooth","Wider","Band","Energy",
       "Fast","Secant","Lateral","Sharper","Robust","Reduced","Flexible")


class Expansion(K.Coupled):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        width=1024 if name=="Wider" else (384 if name=="Reduced" else 768)
        if name=="Fast":
            self.read=nn.Sequential(nn.Linear(424,384),*(C.Unit(384)for _ in range(3)),
                                    nn.LayerNorm(384))
        self.amplitude=nn.Linear(384,width)
        self.incident=nn.Linear(168,width,bias=False)
        self.out=nn.Linear(width,160,bias=False)
        if name in ("Signed","Lateral","Secant","Energy","Robust"):
            self.coeff=.21

    def extract(self,x):
        z,f,g=self.coordinates(x)
        a,_=F.canonical(x)
        b=self.probability(a)[:,None]
        u=O.project(a,self.map)*f
        e=(1.-b)*(u@self.basis_in[0])+b*(u@self.basis_in[1])
        context=self.read(torch.cat([z,e],2))
        # Exposure does not enter the direction of the learned filter.
        h=self.amplitude(context)
        v=self.incident(e)
        if self.style=="Linear":
            v=self.incident(torch.cat([u,u@self.white],2))
        if self.style in ("Signed","Secant","Cut","Lateral","Robust","Energy"):
            w=h.tanh()
        else:
            w=nn.functional.silu(h)
        if self.style in ("Band","Smooth"):
            v=v.tanh()
        if self.style=="Flexible":
            v=v+1.
        if self.style=="Cut":
            h=h*0.
            w=h+1.
        raw=self.out(v*w)
        idx=self.restore[None].expand(len(x),-1,-1)
        return torch.gather(raw,2,idx)*f*g[:,None],g,context


def loss(p,y,q,net):
    base=A.objective(p,y,q,net)
    if net.style not in ("Signed","Secant","Energy","Lateral","Robust","Sharper"):
        return base
    m=q[:,9:169]
    a,b=(O.contrast(t.index_select(1,net.core))for t in (m-y,y))
    power=lambda v:v.square().mean(-1)
    # Local reference, with floor anchored by sibling motion. A dominating
    # outlier in one batch cannot hide the weak, well-resolved responses.
    energy=power(b)
    scale=energy[:,:,1:]+.00002*energy[:,:,:1]+1.e-6
    if net.style=="Energy":
        scale=scale.mean(1,keepdim=True)
    r=power(a[:,:,1:])/scale
    v=(r+.001).sqrt()
    if net.style=="Robust":
        v=(1.+r).log()
    if net.style=="Secant":
        v=v[:,:,:1]
    coeff={"Sharper":.31,"Lateral":.03}.get(net.style,.12)
    return base+coeff*v.mean()


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if name not in TYPES:
        return K.build(mode,kind,data)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Expansion(name,mode,w,d,data),loss
