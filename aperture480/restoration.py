"""Restoration controls and record-conditioned multiscale reconstruction."""
import math,sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

def conv(i,o,k=3):return nn.Conv2d(i,o,k,padding=k//2)
def tiny(m,std=.004):
    nn.init.normal_(m.weight,std=std)
    nn.init.zeros_(m.bias)
    return m

class Res(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.seq=nn.Sequential(conv(n,n),nn.SiLU(),tiny(conv(n,n),.012))
    def forward(self,t):return t+self.seq(t)

class Restore(nn.Module):
    def __init__(self,inputs=1,width=48,outputs=1,depth=2):
        super().__init__()
        c=width
        def blocks(n,d):return nn.Sequential(*[Res(n)for _ in range(d)])
        self.inp=conv(inputs*4,c)
        self.hi=blocks(c,depth)
        self.mid=nn.Sequential(nn.Conv2d(c,c*2,4,2,1),blocks(2*c,depth))
        self.lo=nn.Sequential(nn.Conv2d(2*c,3*c,4,2,1),blocks(3*c,depth+2))
        self.up2=nn.Sequential(conv(3*c,8*c,1),nn.PixelShuffle(2))
        self.up1=nn.Sequential(blocks(c*2,depth),conv(2*c,4*c,1),nn.PixelShuffle(2))
        self.last=nn.Sequential(blocks(c,depth),tiny(conv(c,4*outputs)),nn.PixelShuffle(2))
    def forward(self,x):
        s=self.hi(self.inp(F.pixel_unshuffle(x,2)))
        m=self.mid(s)
        z=self.lo(m)
        return self.last(s+self.up1(m+self.up2(z))).float()

class Gate(nn.Module):
    def forward(self,x):
        a,b=x.chunk(2,dim=1)
        return a*b

class LN(nn.LayerNorm):
    def forward(self,x):
        return super().forward(x.permute(0,2,3,1)).permute(0,3,1,2)

class NAFBlock(nn.Module):
    """Chen et al. Simple Baselines for Image Restoration (ECCV 2022)."""
    def __init__(self,n):
        super().__init__()
        self.dw=nn.Sequential(LN(n),conv(n,n*2,1),nn.Conv2d(n*2,n*2,3,padding=1,groups=n*2),Gate())
        self.proj=conv(n,n,1)
        self.se=nn.Sequential(nn.AdaptiveAvgPool2d(1),conv(n,n,1))
        self.ff=nn.Sequential(LN(n),conv(n,n*2,1),Gate(),conv(n,n,1))
        self.a=nn.Parameter(torch.zeros(1,n,1,1))
        self.b=nn.Parameter(torch.zeros(1,n,1,1))
    def forward(self,x):
        y=self.dw(x)
        t=x+self.a*self.proj(y*self.se(y))
        return t+self.b*self.ff(t)

class NAF(nn.Module):
    def __init__(self,inputs=1,width=24,outputs=1):
        super().__init__()
        c=width
        self.intro=conv(inputs,c)
        self.stage=nn.ModuleList()
        self.recur=nn.ModuleList()
        self.down=nn.ModuleList()
        self.up=nn.ModuleList()
        for k in (1,1,2,3):
            self.stage.append(nn.Sequential(*[NAFBlock(c)for _ in range(k)]))
            self.recur.append(NAFBlock(c))
            self.down.append(nn.Conv2d(c,2*c,2,2))
            self.up.append(nn.Sequential(conv(2*c,4*c,1),nn.PixelShuffle(2)))
            c*=2
        self.core=nn.Sequential(*[NAFBlock(c)for _ in range(3)])
        self.finish=tiny(conv(width,outputs))
    def forward(self,x):
        t=self.intro(x)
        enc=[]
        for f,g in zip(self.stage,self.down):
            u=f(t)
            enc.append(u)
            t=g(u)
        t=self.core(t)
        for j in range(len(enc)-1,-1,-1):
            t=self.recur[j](self.up[j](t)+enc[j])
        return self.finish(t).float()

class Image(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        if name=='unet':
            from official import Official
            self.net=Official()
        elif name=='naf':self.net=NAF()
        elif name=='res':self.net=Restore()
        elif name=='fast':self.net=Restore(1,32,1,1)
        elif name=='geom':self.net=Restore(5,48)
        elif name=='band':self.net=Restore(8,48)
        elif name=='deep':self.net=Restore(1,64,1,3)
        elif name=='omni':
            from models.pairwise_conv_avg_model import PairwiseConvAvgModel
            self.net=PairwiseConvAvgModel(dim=2,stages=4,in_channels=3,out_channels=3,inner_channels=32,
                                           conv_layers_per_stage=2)
        else:raise ValueError(name)
        a=torch.linspace(-1.,1.,256)
        i,j=torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('coords',torch.stack([i,j,i*i+j*j,i*j])[None],persistent=False)
    def forward(self,x,ctx=None):
        if self.name=='unet':return self.net(x).float()
        if self.name=='omni':
            u,v=ctx
            tile=lambda a:a[:, :,None].expand(-1,-1,3,-1,-1)
            return self.net(tile(u),tile(v),x.expand(-1,3,-1,-1)).float().mean(1,keepdim=True)
        t=x*5.
        if self.name in ('band','geom'):
            channels=[t,self.coords.expand(len(x),-1,-1,-1)]
            if self.name=='band':
                channels+=[t-F.avg_pool2d(t,h,1,h//2,count_include_pad=False)for h in (3,5,9)]
            t=torch.cat(channels,1)
        return x+.2*self.net(t.contiguous(memory_format=torch.channels_last))

@torch.no_grad()
def context(x,y,idx,seed,n,train=True):
    """Four examples from training only. Exclude each training query."""
    assert len(x)==len(y)==n
    if train:
        j=(idx[:,None]+torch.arange(1,5,device=idx.device))%n
    else:
        base=torch.tensor([0,n//4,n//2,3*n//4],device=idx.device)
        j=(base[None,:]+seed%n).expand(len(idx),-1)%n
    return x[j],y[j]
