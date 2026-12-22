"""Share a local inverse across output orbits, conditioned on sensor evidence.

Orientation, trace origin and amplitude are nuisance factors, but vertical
orientation can couple to the sign of a thermal anomaly. The same encoders
see both parity hypotheses. Innovation is contracted by a data-dependent
scale before returning to physical units. All operations rearrange only
the acquired readings.
"""
from .operator import register,mlp
from .source import rms
import torch,math
from torch import nn
import numpy as np

def tables(plan,swap=False):
    coords=(np.asarray(plan)[:,:2]-9.5)*2
    times=np.asarray(plan)[:,2]
    def key(v,t):return (int(v[0]),int(v[1]),int(t))
    mapping=[np.diag([a,b])for a,b in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if swap:mapping+= [m[::-1] for m in mapping[:4]]
    union=sorted({key(s@c,t)for s in mapping for c,t in zip(coords,times)})
    ix=[[union.index(key(s@c,t))for c,t in zip(coords,times)]for s in mapping]
    size=len(union)
    m=len(mapping)
    mat=torch.zeros(m,size,75)
    for j in range(m):mat[j,ix[j],torch.arange(75)]=1.
    pos=np.indices((4,4)).reshape(2,-1)*2-3
    out=np.stack([((s@pos+3)//2).T@np.array([4,1])for s in mapping])
    parity=torch.tensor([s[1].sum() for s in mapping],dtype=torch.float32)
    return mat,torch.tensor(out,dtype=torch.long),parity

def rates(plan):
    dist=(plan[:,None]-plan[None,:])
    close=(dist[:,:,2]>0)&(np.abs(dist[:,:,:2]).sum(-1)==0)
    t=np.where(close,dist[:,:,2],np.inf)
    ix=t.argmin(1)
    good=close.any(1)
    D=(np.eye(len(plan))-np.eye(len(plan))[ix])[good]
    return torch.as_tensor(D.T,dtype=torch.float32)

class Orbit(nn.Module):
    def __init__(self,plan,variant="Sym",h=128):
        super().__init__()
        self.variant=variant
        m,out,sign=tables(plan,swap=variant in ("Dihedral","Eight"))
        d=rates(plan)
        self.n=m.shape[0]
        self.size=m.shape[1]
        if variant in ("Thermal","Dihedral"):m=m*sign[:,None,None]
        if variant=="Twin":
            m=torch.cat([m,m*sign[:,None,None]],0)
            out=torch.cat([out,out],0)
            sign=torch.cat([torch.ones_like(sign),sign])
            self.n*=2
        register(self,dict(mat=m.view(-1,75).T,mask=m.abs().sum(-1),out=out,
                           sign=sign,rate=d))
        self.start=nn.Linear(self.size*2+4,h)
        self.layers=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),
            nn.SiLU(),nn.Linear(2*h,h))for _ in range(3)])
        self.finish=nn.Linear(h,32)
        self.finish.bias.data.zero_()
        self.finish.weight.data.mul_(.25)

    def branches(self,z):
        a=rms(z@self.rate)
        b=rms(z[:,:8]-z[:,8:16])
        stats=torch.cat((a,b,a.log()*.3,b.log()*.3),1)
        y=(z@self.mat).view(len(z),self.n,-1)
        enc=self.start(torch.cat([y,self.mask.expand(len(z),-1,-1),stats[:,None].expand(-1,self.n,-1)],2))
        for layer in self.layers:enc=enc+layer(enc)
        f=self.finish(enc)
        idx=self.out.expand(len(z),-1,-1)
        p=f[:,:,:16].gather(2,idx)
        u=f[:,:,16:].gather(2,idx)
        if self.variant in ("Thermal","Twin","Dihedral"):
            p=p*self.sign[None,:,None]
        if self.variant!="Unit":
            p=p*(a[:,None]+.003).pow(.72)
        return p,u

    def forward(self,z):
        p,u=self.branches(z)
        return (p*u.softmax(1)).sum(1)
