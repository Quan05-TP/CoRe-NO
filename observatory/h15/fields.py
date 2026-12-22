"""Group-conditioned spatial transfer across a hidden patch.

Internal coordinates are not sensors. The same exterior measurements are
transported to each queried cell by a learned time-delay and spatial
filter. Local event alignment and two-scale contrasts are shared over
reflections of the entire input. No reflected samples are acquired.
"""
import torch,math
from torch import nn
from .operator import register,mlp
from .source import rms
from . import layout
import numpy as np

def reflect(plan):
    # Map each target query to a canonical quadrant. An unpaired exterior
    # sample is re-encoded by coordinates, never obtained from the archive.
    u=np.asarray(layout.CENTER)
    w=np.where(u<9.5,1.,-1.)
    g=(plan[None,:,:2]-u[:,None,:])*w[:,None,:]
    d=(np.abs(g).sum(-1))**.5
    t=np.broadcast_to(plan[None,:,2],d.shape)
    k=np.sqrt((g*g).sum(-1))
    pos=np.concatenate((g*.14,k[:,:,None]*.12,t[:,:,None]/16.,
        np.stack([np.cos((k+c*t)*r)for c in (.17,.22,.27,.34) for r in (.8,1.6)],-1),
        np.stack([np.exp(-.5*((g[:,:,1]+t*c)/2)**2)for c in (-2.,-.7,.7,2.)],-1)),2)
    return torch.as_tensor(pos,dtype=torch.float32)

class Field(nn.Module):
    def __init__(self,plan,variant="Field",h=48):
        super().__init__()
        self.variant=variant
        coords=reflect(plan)
        register(self,dict(coords=coords))
        self.kernel=mlp(16,h,h)
        self.base=mlp(75,192,128)
        self.mix=nn.Sequential(nn.Linear(h+128,96),nn.SiLU(),nn.Linear(96,64),
                               nn.SiLU(),nn.Linear(64,1))
    def forward(self,z):
        k=self.kernel(self.coords).view(16,75,-1)
        a=(z@k.transpose(1,2).reshape(-1,75).T).view(len(z),16,-1)
        global_info=self.base(z)[:,None].expand(-1,16,-1)
        return self.mix(torch.cat([a,global_info],-1)).squeeze(-1)

class Lattice(nn.Module):
    """Samples a fixed set of signed spatial filters in four orientations."""
    def __init__(self,plan,variant="Lattice",h=96):
        super().__init__()
        self.variant=variant
        # Apply the same network to orientation canonical forms. A group
        # permutation acts only on the common readings. Asymmetric leftovers
        # are represented separately using support-aware scatter.
        coords=(np.asarray(plan)[:,:2]-9.5)*2
        def key(v,t):return (int(v[0]),int(v[1]),int(t))
        mapping=[np.array([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
        union=sorted({key(c*s,t)for s in mapping for c,t in zip(coords,plan[:,2])})
        ix=[[union.index(key(c*s,t))for c,t in zip(coords,plan[:,2])]for s in mapping]
        size=len(union)
        mat=torch.zeros(4,size,75)
        for j in range(4):mat[j,ix[j],torch.arange(75)]=1.
        out=torch.arange(16).view(4,4)
        transform=torch.stack([out,out.flip(0),out.flip(1),out.flip((0,1))]).reshape(4,16)
        register(self,dict(mat=mat.view(-1,75).T,mask=mat.sum(-1),out=transform))
        self.proj=nn.Linear(size*2,h)
        self.layers=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),nn.SiLU(),
                        nn.Linear(2*h,h))for _ in range(3)])
        self.mean=nn.Linear(h,16)
        self.mix=nn.Linear(h,16)
        self.mix.weight.data.zero_()
        self.mix.bias.data.zero_()
        self.mean.bias.data.zero_()
        self.size=size

    def forward(self,z):
        x=(z@self.mat).view(len(z),4,-1)
        a=self.proj(torch.cat((x,self.mask.expand(len(z),-1,-1)),2))
        for layer in self.layers:
            a=a+layer(a)
        i=self.out.expand(len(z),-1,-1)
        p=self.mean(a).gather(2,i)
        u=self.mix(a).gather(2,i)
        return (p*torch.softmax(u,1)).sum(1)
