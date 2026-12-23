"""Sparse-input, fixed-budget adaptations. See REFERENCES.md for departures.

Target locations are midpoints in frame units and cell centers. Masks
are derived from the requested positions, never imputed from the answer.
"""
import copy,math
import numpy as np
import torch
from torch import nn
from ..h15 import operator,reader,readers
from ..h15.source import rms
from ..h17.propagation import locations


class Field(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.plan=plan=reader.geometry(name)
        times=np.unique(plan[:,2])
        mask=(plan[None,:,2]==times[:,None]).astype("f4")
        t,x,y=locations().T
        site=torch.stack([t/3.5,(x-5.)/5.,(y-5.5)/5.],1)
        center=torch.arange(500).view(5,10,10)[-1,3:7,3:7].flatten()
        operator.register(self,dict(mask=torch.tensor(mask),central=center,site=site,
                                     times=torch.tensor(times,dtype=torch.float32)))

    def history(self,z):
        return torch.cat([z[:,None]*self.mask,self.mask.expand(len(z),-1,-1)],-1)

    def forward(self,z):
        return self.field(z)[:,self.central]


class Oscillation(nn.Module):
    def __init__(self,inp,out,rank):
        super().__init__()
        operator.register(self,dict(freq=torch.randn(inp,rank)/math.sqrt(inp)*1.35,
                                    phase=torch.rand(rank)*2*math.pi))
        self.project=nn.Linear(rank,out)

    def forward(self,x):return self.project(torch.sin(x@self.freq+self.phase))

class RecurrentINR(Field):
    """Adapt the Fourier multi-component STRIDE variant to increments."""
    def __init__(self,name,h=160,d=48):
        super().__init__(name)
        self.d=d
        # Separate slots for a sensor even if absent on one interval.
        self.lstm=nn.LSTM(150,h,2,batch_first=True)
        self.fourier=nn.Parameter(torch.randn(3,24)*2.2)
        self.state=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,3*d))
        self.f1=Oscillation(48,d,96)
        self.f2=Oscillation(d,d,96)
        self.f3=Oscillation(d,d,96)
        self.out=Oscillation(d,1,96)
    def field(self,z):
        h=self.lstm(self.history(z))[1][0][-1]
        a,b,c=self.state(h).chunk(3,1)
        xy=self.site@self.fourier
        first=self.f1(torch.cat([xy.cos(),xy.sin()],1))
        v=self.f2(first[None]+a[:,None])
        w=self.f3(v+b[:,None])
        return self.out(w+c[:,None]).squeeze(-1)


class Voronoi(Field):
    """One FNO on the nearest-neighbor representation, one temporal trunk."""
    def __init__(self,name,d=20):
        super().__init__(name)
        uv=np.indices((20,20)).reshape(2,-1).T
        grid=np.linalg.norm(uv[:,None]-self.plan[None,:,:2],axis=-1)
        ids=[]
        spacing=[]
        for t in np.unique(self.plan[:,2]):
            g=np.where(self.plan[None,:,2]==t,grid,1.e4)
            ids.append(g.argmin(1))
            spacing.append(g.min(1))
        freq=torch.tensor([.07,.12,.24,.41,.63,.93,1.52,2.39])
        pair=(self.site.view(5,100,3)[:,:1,0]*3.5-self.times[None,:])[:,:,None]*freq
        operator.register(self,dict(indices=torch.tensor(np.stack(ids)).long(),
                distance=torch.tensor(np.stack(spacing)).float().view(-1,20,20)*.1,
                relative=torch.cat([pair.sin(),pair.cos()],2).flatten(1)))
        self.mlp=operator.mlp(self.relative.size(1),96,d)
        self.body=nn.Sequential(nn.Conv2d(2*len(ids),d,1),
                       *[readers.Spectral(d,6)for _ in range(4)],nn.Conv2d(d,d,1))
    def field(self,z):
        h=z[:,self.indices].view(len(z),-1,20,20)
        h=torch.cat([h,self.distance[None].expand(len(z),-1,-1,-1)],1)
        branch=self.body(h)[:,:,5:15,5:15].flatten(2)
        return (self.mlp(self.relative)@branch).flatten(1)


class Mixer(nn.Module):
    """Small pre-normalized residual attention without stochastic dropout."""
    def __init__(self,h):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,3*h))
        self.out=nn.Linear(h,h)
        self.mlp=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,h))
    def forward(self,x):
        q,k,v=self.qkv(x).chunk(3,-1)
        def heads(t):return t.view(*x.shape[:2],4,-1).transpose(1,2)
        w=((heads(q)@heads(k).transpose(-1,-2))/math.sqrt(q.size(-1)//4)).softmax(-1)
        h=x+self.out((w@heads(v)).transpose(1,2).flatten(2))
        return h+self.mlp(h)


class Latent(nn.Module):
    def __init__(self,d,steps,h):
        super().__init__()
        self.frame=nn.Linear(d,h)
        self.id=nn.Parameter(torch.randn(1,steps,h)*.1)
        self.encoder=nn.Sequential(Mixer(h),Mixer(h),nn.LayerNorm(h))
    def forward(self,x):
        return self.encoder(self.frame(x)+self.id)


class Grounded(Field):
    """Full-view prediction with a teacher and shared nonlinear decoder.

    The five input records need not coincide with any of the five
    supervised time intervals. Keep separate tokens for the two grids.
    The complete view exists only on numerical training rows with all
    500 labels. The context branch never encodes answer tokens.
    """
    def __init__(self,name,h=112):
        super().__init__(name)
        self.encoder=Latent(150,10,h)
        self.teacher=copy.deepcopy(self.encoder).requires_grad_(False)
        self.available=nn.Linear(1,h)
        self.predictor=nn.Sequential(Mixer(h),Mixer(h),nn.LayerNorm(h))
        self.decoder=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,100))
        avail=torch.cat([self.mask.mean(1),self.mask.new_zeros(5)])[:,None]
        operator.register(self,dict(avail=avail))

    def context(self,x):
        empty=x.new_zeros(len(x),5,150)
        z=self.encoder(torch.cat([x,empty],1))
        return self.predictor(z+self.available(self.avail))

    def response(self,z):
        return self.decoder(z[:,5:]).flatten(1)

    def field(self,z):
        return self.response(self.context(self.history(z)))

    def learning(self,z,y,count):
        x=self.history(z)
        predicted=self.context(x)
        f=self.response(predicted)
        h=y[-count:,16:516].view(count,5,100)
        # Bound extreme views only for teacher inputs. The physical
        # loss has exactly the same labels as the other dense models.
        filled=torch.cat([h.clamp(-6.,6.),z.new_ones(count,5,50)],-1)
        complete=torch.cat([x[-count:],filled],1)
        online=self.encoder(complete)
        full=self.response(online).view(count,5,100)
        with torch.no_grad():
            target=self.teacher(complete)
        similarity=(predicted[-count:]-target).square().mean()
        grounding=operator.objective(full,h)
        spread=(.50-(online.var(0,unbiased=False)+.0001).sqrt()).relu().square().mean()
        aux=.06*similarity+.15*grounding+.04*spread
        return f,aux

    @torch.no_grad()
    def update_teacher(self):
        torch._foreach_lerp_(list(self.teacher.parameters()),list(self.encoder.parameters()),.008)


def build(name,kind):
    return dict(Recurrent=RecurrentINR,Voronoi=Voronoi,Grounded=Grounded)[kind](name)
