"""Root a short-interval spatial map in observations at the same time.

A product of bounded functions of level and rate estimates a
scale-conditioned map. Overall amplitude vanishes with the measured
time difference. Fit without changing the temporal stride, by using
the measured interval itself as the spatial supervision interval.
"""
import numpy as np
import torch
from torch import nn
from . import synchronous as L
O,J=L.O,L.J
RANK=512


def basis(n,rank=RANK):
    r=np.random.default_rng(63287247+rank)
    a=r.normal(size=(n,rank*2))/np.sqrt(n)
    return torch.as_tensor(a,dtype=torch.float32)


def lifts(x,index,flip,proj,name):
    a,b=x.index_select(1,index.flatten()).view(len(x),4,2,-1).unbind(2)
    polarity=torch.sigmoid(19.*(a[:,0].mean(1,keepdim=True)-.244))[:,None]
    d=a-b
    if name=="NoShape":
        a=a*0.+.5*polarity
        b=b*0.+.5*polarity
    v=(a+b)*.5-.5*polarity
    norm=lambda z:z.square().mean(-1,keepdim=True).sqrt()
    speed=norm(d)
    f=1.-2.*polarity*flip
    rate=d/speed.clamp_min(1.e-10)
    if name=="NoRate":
        rate=rate*0.
    # Reflection on the thermal prior applies to the input of the
    # nonlinear map, then to its output, not to the product alone.
    normalized=v/(norm(v-v.mean(-1,keepdim=True))+.003)
    h=torch.cat([rate,normalized],-1)*f
    p,q=(h@proj).tanh().chunk(2,-1)
    cross=p*q
    if name=="Linear":
        cross=cross*0.
    return torch.cat([h,cross*2.5],-1)*speed,f,polarity


def solve(data,index,flip,proj,restore,name):
    device=data[0].device
    width=proj.shape[0]+proj.shape[1]//2
    index,flip,proj,restore=[v.to(device)for v in (index,flip,proj,restore)]
    # Double precision accumulation for the ridge fit. Each group is
    # complete, even if adjacent ages share a starting configuration.
    def fit(parts):
        g=torch.zeros((width,width+40),device=device,dtype=torch.double)
        for part in parts:
            chunks=part.view(-1,8,4,235)
            # Spread selection over the training set, including both ages.
            j=(torch.arange(min(2048,len(chunks)),device=device,dtype=torch.long)*len(chunks)
                    //min(2048,len(chunks)))
            raw=chunks.index_select(0,j).view(-1,235)
            for a in raw.split(2048):
                obs,f,_=lifts(a[:,:75],index,flip,proj,name)
                label=3 if name=="Lead" else 1
                z=a[:,75:].reshape(-1,4,40)[:,label]*40.
                y=torch.gather(z[:,None].expand(-1,4,-1),2,restore[None].expand(len(a),-1,-1))*f
                pairs=torch.cat([obs,y],-1).view(-1,width+40).double()
                g+=pairs[:,:width].T@pairs
        u=g[:,:width]
        # Omitted interactions in the linear control should not dilute the ridge.
        size=proj.shape[0] if name=="Linear" else width
        ridge=(.03 if name!="Smooth" else .32)*torch.trace(u).clamp_min(1.e-9)/size
        eye=torch.eye(width,device=device,dtype=g.dtype)
        w=torch.linalg.solve(u+ridge*eye,g[:,width:])
        return w.float()
    return torch.stack([fit(data[:2]),fit(data[2:])])


class Local(nn.Module):
    def __init__(self,mode,name,data=None):
        super().__init__()
        self.name=name
        i=torch.as_tensor(L.receivers(mode))
        proj=basis(i.shape[-1]*2)
        flip=torch.tensor([0.,0.,1.,1.]).view(1,4,1)
        rest=torch.as_tensor(O.grid(mode)[1][:,:40])
        self.register_buffer("indices",i)
        self.register_buffer("flip",flip)
        self.register_buffer("restore",rest)
        self.register_buffer("projection",proj)
        if data is None:
            w=torch.zeros(2,proj.shape[0]+RANK,40)
        else:
            w=solve(data,i,flip,proj,rest,name)
        self.register_buffer("weights",w)

    def forward(self,x):
        u,f,c=lifts(x,self.indices,self.flip,self.projection,self.name)
        a,b=self.weights.unbind(0)
        z=(1.-c)*(u@a)+c*(u@b)
        return torch.gather(z,2,self.restore[None].expand(len(x),-1,-1))*f
