"""Structured nonlocal correction for sparse BP *images* only.

The virtual detectors are a feature transform. Their coordinates have no
instrument supervision and need not equal true detector positions. Forward
and reverse resampling use different quadrature and are not exact adjoints.
"""
from pathlib import Path
import math,sys
import torch
from torch import nn
import torch.nn.functional as F
from restoration import Restore
from imaging525 import Translation

MODES=('global','curved','scrambled','local-control','line','peak-arc','pure-arc')

class ArcTransform(nn.Module):
    def __init__(self,mode,M=20,R=192,N=128):
        super().__init__()
        self.M,self.R,self.N=M,R,N
        self.mode=mode
        assert R>1 and N>1 and M>1
        self.bias=nn.Parameter(torch.zeros(M))
        self.depth=nn.Parameter(torch.zeros(M))
        self.gate=nn.Parameter(torch.zeros(1,2,M,1))
        self.register_buffer('phi',torch.arange(M)*(2.*math.pi/M),persistent=False)
        self.register_buffer('bins',torch.linspace(-1.42,1.42,R),persistent=False)
        self.register_buffer('samples',torch.linspace(-1.,1.,N),persistent=False)
        self.register_buffer('channels',torch.linspace(-1.,1.,M),persistent=False)
        a=torch.linspace(-1.,1.,96)
        i,j=torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('xy',torch.stack((j,i),-1),persistent=False)
        self.mix=nn.Sequential(nn.Conv2d(3,16,(3,5),padding=(1,2)),nn.SiLU(),
            nn.Conv2d(16,16,(3,7),padding=(1,6),dilation=(1,2)),nn.SiLU(),nn.Conv2d(16,2,1))
        self.combine=nn.Conv2d(2,4,3,padding=1,bias=False)
        nn.init.normal_(self.combine.weight,std=.025)

    def coordinates(self):
        # Ordered directions with bounded offsets. An aperture gate can
        # suppress uninformative directions. The field lies inside the unit square.
        phi=self.phi+(math.pi/self.M)*self.bias.tanh()
        rad=3.25+1.45*self.depth.tanh()
        normal=torch.stack((phi.cos(),phi.sin()),1)
        axis=torch.stack((-normal[:,1],normal[:,0]),1)
        u=self.bins[None,:,None,None]
        if self.mode=='line':
            # Plane-wave counterpart with the same learned lateral bandwidth.
            v=self.samples[None,None,:,None]*(1.42*(rad/3.25))[:,None,None,None]
            pts=u*normal[:,None,None]+v*axis[:,None,None]
            distance=(self.xy[None]*normal[:,None,None]).sum(-1)
            weight=torch.ones_like(pts[...,0])
        else:
            r=rad[:,None,None,None]
            a=torch.asin(1.42/r)*self.samples[None,None,:,None]
            dc=-r*normal[:,None,None]
            pts=dc+(r+u)*(a.cos()*normal[:,None,None]+a.sin()*axis[:,None,None])
            distance=((self.xy[None]-dc).square().sum(-1)).clamp_min(.001).sqrt()-r[...,0]
            weight=((r+u)/r)[...,0]
        if self.mode=='scrambled':
            distance=distance[(torch.arange(self.M,device=rad.device)*7+3)%self.M]
        rev=torch.stack((distance/1.42,self.channels[:,None,None].expand_as(distance)),-1)
        return pts,weight,rev

    def forward(self,x):
        b=len(x)
        g,w,inv=self.coordinates()
        # Three scalar maps per input. Downstream memory is linear in the
        # number of chosen virtual directions, independent of backbone width.
        z=F.grid_sample(x,g.reshape(1,self.M*self.R,self.N,2).expand(b,-1,-1,-1),
                        padding_mode='zeros',align_corners=True)
        sin=(z.reshape(b,3,self.M,self.R,self.N)*w).sum(-1)/math.sqrt(self.N)
        y=self.mix(sin)*self.gate.sigmoid()
        v=F.grid_sample(y,inv.reshape(1,self.M*96,96,2).expand(b,-1,-1,-1),
                        padding_mode='zeros',align_corners=True)
        q=v.reshape(b,2,self.M,96,96).sum(2)/math.sqrt(self.M)
        return F.interpolate(self.combine(q),size=x.shape[-2:],mode='bilinear',align_corners=True)

class Global(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def statistics(self,x):
        top=x.flatten(1).topk(32,1).values
        return torch.stack([top[:,0],top[:,:4].mean(1),top.mean(1),
                            x.square().mean((1,2)).clamp_min(1.e-10).sqrt()*10.,
                            (x<-.1999).float().mean((1,2))*100.],1)
    def forward(self,x,y,z):
        # Detach the peak feature so a reconstruction cannot create a
        # spurious isolated pixel to change the scale of all other pixels.
        r=torch.cat([self.statistics(p.detach())for p in (x,y,z)],1)
        return (.25*self.mlp(r).tanh()).exp().view(-1,1,1)

class Context(nn.Module):
    def __init__(self,mode,width=64,depth=3):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.core=Restore(8,width,12,depth)
        if mode!='curved':self.gain=Global()
        if mode not in ('global','local-control'):self.arc=ArcTransform(mode)
        if mode=='local-control':
            self.arc=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.SiLU(),
                nn.Conv2d(16,16,3,padding=3,dilation=3),nn.SiLU(),nn.Conv2d(16,4,1))
        q=torch.linspace(-1.,1.,256)
        a,b=torch.meshgrid(q,q,indexing='ij')
        self.register_buffer('coords',torch.stack((a,b,a*a+b*b,a*b))[None],persistent=False)

    def forward(self,x,candidate,target=None):
        a,b,c=candidate.unbind(1)
        if self.mode=='pure-arc':
            a=x
            b=x
            c=x
        design=torch.stack((5.*b,8.*(x-b),8.*(a-b),8.*(c-b)),1)
        if self.mode!='global':
            z=torch.stack((5.*x,8.*(x-b),8.*(a-b)),1)
            design=design+self.arc(z)
        t=torch.cat((design,self.coords.expand(len(x),-1,-1,-1)),1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            u=self.core(t.clamp(-8.,8.).contiguous(memory_format=torch.channels_last))
        pred=b+.16*u[:,0]
        if self.mode!='curved':pred=pred*self.gain(x,b,pred)
        return pred,u[:,1:3].clamp(-7.,5.),0.

def factory(mode,width,depth):
    if mode in MODES:return Context(mode,width,depth)
    return Translation(mode,width,depth)

def run(root,slot,arms,seed,steps,seconds=0):
    from bp525 import execute
    from contexts524 import TASKS
    assert len(arms)==2
    execute(root,slot,TASKS[slot%4],arms[slot//4],seed,steps,seconds,factory=factory)
if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3].split(','),int(sys.argv[4]),int(sys.argv[5]))
