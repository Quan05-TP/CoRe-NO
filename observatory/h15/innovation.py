"""Learn propagation after separating the part of each observation predictable
from a causally earlier subset. The innovation and the predictable signal
live in different noise regimes and have different extrapolation operators.

A finite set of input-independent causal filters is estimated from the
training fold, with no access to target data or unobserved test requests.
Filters span the constant-mean quotient, so this transformation is
information preserving there. Alternate orientations are reindexings.
"""
import numpy as np
import torch
from torch import nn
from . import orbit,layout,quotient,laws,pack
from .source import rms,norm
from .operator import register

def products(fit):
    cov=[]
    for x,_ in fit:
        z,_=norm(x)
        cov.append((z.T@z/len(x)).double())
    return torch.stack(cov).mean(0)

def increments(plan,g,kind="Causal",ridge=.007):
    """Each active row uses the original measurements that were taken before
    that frame or farther away. Include an intercept via ordinary kriging.
    This prevents a sample-wide mean from leaking future values into errors.
    """
    dim=len(g)
    dist=(np.abs(plan[:,:2]-9.5)).max(1)
    t=plan[:,2]
    if kind=="Inward":
        allowed=(dist[:,None]>dist[None,:])|((dist[:,None]==dist[None,:])&(t[:,None]<t[None,:]))
    elif kind=="Reverse":
        allowed=t[:,None]>t[None,:]
    elif kind=="All":
        allowed=~np.eye(dim,dtype=bool)
    else:
        allowed=t[:,None]<t[None,:]
    device=g.device
    m=torch.as_tensor(allowed.T,device=device,dtype=g.dtype)
    eye=torch.eye(dim,device=device,dtype=g.dtype)
    op=(g[None]+ridge*eye)*m[:,None,:]*m[:,:,None]+torch.diag_embed(1.-m)
    sol=torch.linalg.solve(op,torch.stack((g*m,m),-1))
    a,b=sol.unbind(-1)
    w=a+b*((1-a.sum(1,keepdim=True))/b.sum(1,keepdim=True).clamp_min(1.e-10))
    A=eye-w
    v=(A@g*A).sum(1).clamp_min(ridge*.1)
    return (A.T/(v+ridge).sqrt()).float(),w.float().T

def whitener(g):
    d,u=torch.linalg.eigh(g)
    return ((u/(.007+d.clamp_min(0)).sqrt())@u.T).float()

def mode_matrices():
    # For a given DCT-II band there are only two valid output signs under
    # reflection. Diagonal per-orientation weights live in physical space.
    return laws.dct()

class Innovation(nn.Module):
    def __init__(self,plan,gram,kind="Causal",width=160,groups=8):
        super().__init__()
        self.kind=kind
        self.width=width
        m,out,sg=orbit.tables(plan,swap=groups==8)
        if groups==4:
            m=m*sg[:,None,None]
        else:sg=torch.ones_like(sg)
        f,B=increments(plan,gram,kind)
        if kind=="White":f=whitener(gram)
        if kind=="Base":f=torch.eye(len(gram),device=gram.device)
        n,size,_=m.shape
        self.n,self.size=n,size
        r=orbit.rates(plan)
        mat=m.view(-1,75).T
        # Shared hidden frame projections. Collapse support into a separate
        # small fixed matrix; only the observation mapping is stochastic.
        reg=dict(mat=mat,filter=f.cpu(),mask=m.abs().sum(-1),out=out,sign=sg,rate=r,
                 q=mode_matrices())
        register(self,reg)
        h=width
        self.entry=nn.Linear(3*size+8,h)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),
             nn.SiLU(),nn.Linear(2*h,h))for i in range(3)])
        self.final=nn.Linear(h,32)
        self.final.bias.data.zero_()
        self.final.weight.data.mul_(.2)
    def encode(self,z):
        i=z@self.filter
        r=rms(z@self.rate)
        d=rms(z[:,:8]-z[:,8:16])
        h=rms(i)
        k=rms(i[:,:8])
        stats=torch.cat([r,d,h,k],1)
        stats=torch.cat([stats,.25*stats.log()],1)
        rows=(z@self.mat).view(len(z),self.n,self.size)
        resid=((i/(h+.1))@self.mat).view(len(z),self.n,self.size)
        x=torch.cat([rows,resid,self.mask.expand(len(z),-1,-1),stats[:,None].expand(-1,self.n,-1)],2)
        a=self.entry(x)
        for block in self.blocks:
            a=a+block(a)
        return a,r,d,h
    def components(self,z):
        a,r,d,h=self.encode(z)
        p,v=self.final(a).chunk(2,2)
        if self.kind=="Spectral":
            p=p@self.q.T
        ix=self.out.expand(len(z),-1,-1)
        p=p.gather(2,ix)*self.sign[None,:,None]
        v=v.gather(2,ix).softmax(1)
        p=p*(r+.002)[:,None].pow(.73)
        return (p*v).sum(1),p,v
    def forward(self,z):return self.components(z)[0]
