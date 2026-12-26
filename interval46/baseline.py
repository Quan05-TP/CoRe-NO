"""Equal input benchmark readers for reconstruction at three delays.

All readers receive the same 25 time series. No delay gets the
observations from the other windows in the evaluation set.
"""
import numpy as np
import torch
from torch import nn
from .geometry import points,CORE


def normalize(x):
    x=x.reshape(-1,3,25)
    a=x-x.mean((1,2),keepdim=True)
    size=a.square().mean((1,2),keepdim=True).clamp_min(1.e-30).sqrt()
    b=a/size
    d=torch.diff(b,dim=1)
    level=(d.square().mean((1,2),keepdim=True)+.000004).sqrt()
    v=torch.cat([b,d/level],1)
    return v,size*level


class Objective(nn.Module):
    def loss(self,v,_):
        x=v[:,:75]
        y=v[:,75:].reshape(-1,3,16)
        pred,s=self.estimate(x)
        return (((y/s-pred).square().mean(2)+1.e-5).sqrt()).mean()

    def forward(self,x):
        out,s=self.estimate(x)
        return out*s


def block(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.SiLU(),nn.Linear(b,b),
                         nn.LayerNorm(b),nn.SiLU(),nn.Linear(b,c))


class Fourier(nn.Module):
    # Real sine/cosine coordinates implement the first nine rFFT modes.
    def __init__(self,h=64):
        super().__init__()
        d=torch.arange(9)[:,None]*torch.arange(25)[None,:]*(2.*torch.pi/25.)
        r=torch.ones(9,1)*(2./25.)**.5
        r[0]=(1./25.)**.5
        self.register_buffer("co",d.cos()*r)
        self.register_buffer("si",d.sin()*r)
        self.mix=nn.Parameter(torch.randn(2,9,h,h)*(.5/h)**.5)
        self.lin=nn.Linear(h,h)
        self.act=nn.SiLU()

    def forward(self,x):
        u=(self.co@x).transpose(0,1)
        v=(self.si@x).transpose(0,1)
        a,b=self.mix.unbind()
        r=(u@a-v@b).transpose(0,1)
        j=(u@b+v@a).transpose(0,1)
        return self.act(self.lin(x)+self.co.T@r+self.si.T@j)


class Mixer(nn.Module):
    def __init__(self,h=64):
        super().__init__()
        self.qkv=nn.Linear(h,h*3)
        self.layer=nn.Sequential(nn.Linear(h,h),nn.LayerNorm(h))
        self.ff=block(h,128,h)

    def forward(self,x):
        u=self.qkv(x).reshape(len(x),25,3,4,16).permute(2,0,3,1,4)
        q,k,v=u.unbind()
        y=((q@k.transpose(-2,-1))*.25).softmax(-1)@v
        x=x+self.layer(y.transpose(1,2).reshape(len(x),25,64))
        return x+self.ff(x)


class Reader(Objective):
    def __init__(self,layout,kind):
        super().__init__()
        self.kind=kind
        a=np.asarray(points(layout))-9.5
        order=np.arctan2(a[:,0],a[:,1]).argsort()
        self.register_buffer("order",torch.as_tensor(order,dtype=torch.long))
        self.register_buffer("place",torch.tensor(a[order]/5.,dtype=torch.float32))
        if kind=="Dense":
            self.body=block(125,512,48)
        elif kind=="DeepONet":
            self.body=block(125,384,192)
            self.trunk=block(2,96,64)
            self.register_buffer("goal",torch.tensor((np.asarray(CORE)-9.5)/2.,dtype=torch.float32))
        else:
            self.embed=nn.Linear(7,64)
            if kind=="Conv":
                self.body=nn.Sequential(*[nn.Sequential(nn.Conv1d(64,64,5,padding=2,
                         padding_mode="circular"),nn.SiLU())for _ in range(4)])
            else:
                assert kind in ("Attention","Fourier")
                unit=Mixer if kind=="Attention"else Fourier
                self.body=nn.Sequential(unit(),unit(),unit())
            self.out=block(25*64,256,48)

    def estimate(self,x):
        b,s=normalize(x)
        if self.kind=="Dense":out=self.body(b.flatten(1))
        elif self.kind=="DeepONet":
            out=self.body(b.flatten(1)).reshape(-1,3,64)@self.trunk(self.goal).T*.125
        else:
            z=torch.cat([b.transpose(1,2).index_select(1,self.order),
                     self.place[None].expand(len(x),-1,-1)],2)
            z=self.embed(z)
            if self.kind=="Conv":z=z.transpose(1,2)
            out=self.out(self.body(z).flatten(1))
        return out.reshape(-1,3,16),s
