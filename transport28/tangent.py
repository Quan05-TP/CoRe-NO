"""Estimate externally recoverable strip responses from paired *training* runs.

Two different tangent spaces are fitted. A common change of initial state
and a finite intervention on the same initial state have distinct maps.
There is no intervention pair at deployment. Only fitted matrices survive.
"""
import torch
from torch import nn
from . import closure as J
A,F,O,M,C=J.A,J.F,J.O,J.M,J.C


@torch.no_grad()
def moments(data,mode,count=65536):
    device=data[0].device
    index,reverse=(torch.as_tensor(a,device=device)for a in O.grid(mode))
    had=torch.tensor([[1,1,1,1],[-1,1,-1,1],[1,1,-1,-1],
                      [-1,1,1,-1]],device=device,dtype=torch.double)*.5
    result=[]
    for sample in data:
        cross=torch.zeros(4,244,244,dtype=torch.double,device=device)
        n=0
        for p in sample[:count].split(1024):
            assert p.shape[1:]==(4,235)
            raw=p.double()
            x=raw[:,:,:75]
            x=x-x.mean(-1,keepdim=True)
            # A scalar common to all siblings preserves differences.
            r=x.square().mean((1,2),keepdim=True).sqrt().clamp_min(1.e-7)
            xx=O.project((x/r).flatten(0,1),index)
            yy=(raw[:,:,75:]/r).flatten(0,1)
            y=torch.gather(yy[:,None].expand(-1,4,-1),2,reverse[None].expand(len(yy),-1,-1))
            t=torch.cat((xx,y),2).reshape(len(p),4,4*244)
            v=(had@t).transpose(0,1).reshape(4,-1,244)
            cross+=v.transpose(-2,-1)@v
            n+=v.shape[1]
        c=cross/n
        # Equalize the input energy of different contrasts. Scale both
        # sides together, so the map remains in physical units.
        power=c.diagonal(dim1=1,dim2=2)[:,:84].mean(1)
        result.append(c/power[:,None,None].clamp_min(.0001))
    c=torch.stack(((result[0]+result[1])*.5,result[2]))
    return torch.stack((c[:,0],c[:,1:].mean(1)),1)


def spectral(a,fn):
    d,u=torch.linalg.eigh((a+a.transpose(-1,-2))*.5)
    return (u*fn(d.clamp_min(0.))[...,None,:])@u.transpose(-1,-2)


@torch.no_grad()
def analysis(data,mode,reg=.001,cut=.18):
    if data is None:
        return torch.zeros(2,84,168),torch.zeros(2,84,320)
    cov=moments(data,mode)
    xx=cov[:,:,:84,:84]
    xy=cov[:,:,:84,84:]
    yy=cov[:,:,84:,84:]
    wx=spectral(xx,lambda d:(d+reg).rsqrt())
    p=yy.diagonal(dim1=-2,dim2=-1).mean(-1)[:,:,None].clamp_min(1.e-6)
    wy=spectral(yy,lambda d:(d+.016*p).reciprocal())
    white=wx@xy
    r=white@wy@white.transpose(-2,-1)
    # Matrix function, independent of the orientation of tied eigenvectors.
    contracted=spectral(r,lambda d:(1.+cut)*d/(d+cut))
    bank=wx@contracted
    def pack(a):
        return a.transpose(1,2).flatten(2,3).contiguous().float()
    return pack(bank),pack(bank@white)


class Coupled(J.Source):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        bank,lift=analysis(data,mode)
        self.register_buffer("basis_in",bank)
        self.register_buffer("basis_out",lift)
        if name in ("Mix","Lift","Crossed"):
            # A state-dependent linear combination of the two lifts.
            self.blend=nn.Sequential(nn.Linear(384,2),nn.Tanh())
        if name in ("Gate","Crossed"):
            self.modulate=nn.Linear(168,384,bias=False)

    def extract(self,x):
        z,f,g=self.coordinates(x)
        a,_=F.canonical(x)
        t=self.probability(a)[:,None]
        u=O.project(a,self.map)*f
        def apply(buf):
            return (1.-t)*(u@buf[0])+t*(u@buf[1])
        h=apply(self.basis_in)
        if self.style=="OnlyMean":
            h=torch.cat([h[:,:,:84]]*2,2)
        if self.style=="OnlyContrast":
            h=torch.cat([h[:,:,84:]]*2,2)
        context=self.read(torch.cat([z,h],2))
        if hasattr(self,"modulate"):
            context=context*(1.+.5*self.modulate(h).tanh())
        v=self.out(context)*g[:,None]
        if hasattr(self,"blend"):
            p=apply(self.basis_out).reshape(-1,4,2,160)
            d=self.blend(context)
            if self.style=="Lift":
                d=d*.45+.5
            v=v+3.*(p*d[...,None]).sum(2)
        idx=self.restore[None].expand(len(x),-1,-1)
        return torch.gather(v,2,idx)*f,g,context


TANGENT=("Coupled","Gate","OnlyMean","OnlyContrast","Mix","Lift","Crossed")


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if name not in TANGENT:
        return J.build(mode,kind,data)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Coupled(name,mode,w,d,data),J.loss
