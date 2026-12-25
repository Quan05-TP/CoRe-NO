"""Estimate a normal translation from exterior cross spectra.

The two depths see one unknown incident amplitude. A complex correlation
removes common phase and magnitude, yet retains a signed spatial step.
The length of that correlation measures amplitude compatibility only.
It is not by itself a guarantee that the step will persist inward.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import channels
from relay34.continuation import Lift
from inverse29.generators import grid
from relay34.material import MODE

TYPES=("Chain","NoChain","NoAlign","NoLink","Misalign","Clockless","Backwards",
       "ChainWide","Flat","ShapeFree","Cues","Measured","Self",
       "Pure","NoSource","Stationary","Crossed","EnergyOnly",
       "ChainFast","NoCoherence","NativeWide","Pair")


PILOT=("Chain","NoChain","Cues","Misalign","NoAlign","Backwards","Measured",
       "Flat","ShapeFree","NoSource","ChainWide","NativeWide","Pure","NoCoherence",
       "Self","EnergyOnly","Stationary","NoLink","ChainFast")


def analysis():
    x,y,t=grid(MODE)[:75].T
    start=np.flatnonzero((x>=-1.5)&(x<=1.5)&(y<0.)&(y>=-6.5)&(t>=-3))
    assert len(start)==32
    tau=np.arange(-3,1,dtype=float)
    freq=np.array([.10,.22,.39,.61,.90,1.25,1.74,2.42])
    dct=np.cos(np.pi/4*np.arange(4)[:,None]*(np.arange(4)+.5))
    dct/=np.linalg.norm(dct,axis=1,keepdims=True)
    # Fit Re{A exp(-i omega t)} independently at each frequency.
    # The unknown constant at each site is projected out first.
    pair=np.stack((np.cos(freq[:,None]*tau),np.sin(freq[:,None]*tau)),2)
    pair-=pair.mean(1,keepdims=True)
    h=pair.transpose(0,2,1)
    left=np.linalg.solve(h@pair+.042*np.eye(2),h)
    basis=np.zeros((84,2,4,8,2))
    for j in start:
        a,b,c=int(x[j]+1.5),int(-y[j]-5.5),int(t[j]+3)
        basis[j,b]=dct[:,a,None,None]*left[None,:,:,c]
    assert np.max(np.abs(basis.sum(0)))<1.e-10
    # A single translated complex mode determines increments at all
    # requested lags. Use the common spatial synthesis for both sides.
    z=np.exp(-1j*freq[:,None]*np.arange(-1,3))*(1.-np.exp(1j*freq[:,None]))
    four=np.stack((z.real,-z.imag),1)
    dec=(dct[:,None,None,None,:]*four[None,:,:,:,None]).reshape(64,16)
    return torch.tensor(basis.reshape(84,-1),dtype=torch.float32),torch.tensor(dec,dtype=torch.float32)


def multiply(a,b):
    x,y=a.chunk(2,-1)
    r,s=b.chunk(2,-1)
    return torch.cat((x*r-y*s,x*s+y*r),-1)


def powers(z):
    u=multiply(z,z)
    v=multiply(u,u)
    a=torch.stack((z,z,u),-2)
    b=torch.stack((u,v,v),-2)
    # 1,2,3,4,5,6,7,8,9,10.
    three,five,six=multiply(a,b).unbind(-2)
    seven,eight,nine,ten=multiply(
        torch.stack((three,v,five,six),-2),v.unsqueeze(-2)).unbind(-2)
    return torch.stack((z,u,three,v,five,six,seven,eight,nine,ten),-2)

def cross(a,b,eps=.005):
    x,y=a.chunk(2,-1)
    u,v=b.chunk(2,-1)
    d=2./(x.square()+y.square()+u.square()+v.square()+eps)
    return (x*u+y*v)*d,(y*u-x*v)*d


class Reader(nn.Module):
    def __init__(self,k,data=None,width=None):
        super().__init__()
        assert k in TYPES
        d=width or (512 if k in ("NativeWide","ChainWide")else 384)
        self.k=k
        self.angle=True
        self.probe=False
        self.enc=Lift(data,native=k!="ShapeFree")
        self.register_buffer("core",self.enc.core.clone())
        a,b=analysis()
        if k=="Misalign":
            a[:,64:]=a[:,64:].view(84,32,2)[:,np.random.default_rng(2247).permutation(32)].flatten(1)
        self.register_buffer("basis",a)
        self.register_buffer("synthesis",b)
        self.register_buffer("pair",torch.arange(64).view(32,2).T.flatten().contiguous())
        self.register_buffer('reverse',torch.argsort(self.pair))
        self.link=k not in ("NoChain","Cues","NativeWide")
        self.cue=k not in ("NoChain","NativeWide","NoSource")
        if self.cue:self.extra=nn.Linear(128,d,bias=False)
        self.read=nn.Linear(432,d)
        self.body=nn.Sequential(*(channels.Unit(d)for _ in range(2 if k=="ChainFast"else 3)),nn.LayerNorm(d))
        self.skip=k!="Pure"
        if self.skip:self.out=nn.Sequential(nn.Linear(d,d*2),nn.SiLU(),nn.Linear(d*2,160))
        if self.link:self.step=nn.Linear(d,160)

    def decode(self,a,real,imag,h):
        # Refine phase inferred from the exterior with a latent step.
        # The correction and attenuation are tied across all distances.
        c,d,u,v,gate=self.step(h).chunk(5,-1)
        if self.k=="Stationary":v=0.*v;imag=0.*imag
        if self.k=="Pair":gate=0.*gate-9.
        if self.k=="NoLink":real=0.*real;imag=0.*imag
        if self.k=="Backwards":imag=-imag
        # Introduce a small phase correction even if the measured
        # amplitude decays strongly. Avoid a pole at zero magnitude.
        rate=(gate-1.7).sigmoid()
        if self.k=="Measured":
            u=u*0.
            v=v*0.
        if self.k=="Self":
            real=real*0.+1.
            imag=imag*0.
        r=real+.32*u
        s=imag+.32*v
        g=(1.-rate)*(r.square()+s.square()+.16).rsqrt()
        if self.k=="NoCoherence":g=(1.-rate)*(r.square()+s.square()+.01).rsqrt()
        step=torch.cat((r*g,s*g),-1)
        if self.k=="Flat":
            travel=step.unsqueeze(-2).expand(-1,-1,10,-1)
        else:
            travel=powers(step)
        if self.k=="Clockless":travel=travel*0.+torch.cat((g*0.+1.,s*0.),-1).unsqueeze(-2)
        src=multiply(a,torch.cat((c+.14,d),-1))
        z=multiply(src.unsqueeze(-2),travel)
        v=z.index_select(-1,self.reverse)@self.synthesis
        return .27*v.transpose(2,3).flatten(2)

    def forward(self,x):
        f,_,sign,t=self.enc(x)
        v=self.read(f)
        if self.link or self.cue:
            frame=f[...,84:168]
            # Two parallel rows oriented inward, DCT x time.
            a,b=(frame@self.basis).chunk(2,-1)
            a=a.index_select(-1,self.pair)
            b=b.index_select(-1,self.pair)
            if self.k=="Crossed":b=b.roll(8,-1)
            if self.k=="NoAlign":b=a
            r,s=cross(a,b)
            if self.k=="EnergyOnly":r=(r*r+s*s).sqrt();s=0.*s
            if self.cue:
                obs=torch.cat((r,s,.27*a),2).clamp(-3.,3.)
                v=v+self.extra(obs)*.6
        h=self.body(v)
        parts=self.out(h)if self.skip else 0.
        if self.link:parts=parts+self.decode(a,r,s,h)
        q=parts.gather(2,self.enc.undo[None].expand(len(x),-1,-1))*sign
        return q.mean(1)*(40.*t),(40.*t,)


def check():
    torch.manual_seed(2373)
    x,y=torch.randn(2,4,32,dtype=torch.double).chunk(2,-1)
    z=torch.complex(x,y)
    seq=torch.stack([z**i for i in range(1,11)],2)
    torch.testing.assert_close(powers(torch.cat((x,y),-1)),torch.cat((seq.real,seq.imag),-1))
    q=torch.arange(16)*.29
    for k in (1,2,4):
        u=z*torch.exp(-1j*q*k)
        a,b=cross(torch.cat((z.real,z.imag),-1),torch.cat((u.real,u.imag),-1),0.)
        torch.testing.assert_close(torch.complex(a,b),torch.exp(1j*q*k).expand_as(z).to(z.dtype),rtol=1.e-5,atol=1.e-6)
