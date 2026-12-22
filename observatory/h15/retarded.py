"""Signed increments of conditional expectation in two observation orders.

For a fixed source law, the linear least-squares predictor associated with
a nested observation subset is a projection in L2. Differences of nested
projections are orthogonal in the unregularized case. We estimate the
entire decomposition jointly on data, pooled across solvers. Both orders
telescope to exactly the same full-data linear estimator. The estimator
keeps their *contrasts* and innovation energies. They change with arrival
order, spatial distance and frequency. An orientation-shared operator
resolves cancellations and can generate output in every spatial mode.
"""
import torch
from torch import nn
import numpy as np
from . import innovation,coherence,laws,orbit
from .operator import register
from .source import norm,rms

def joint(fit):
    rows=[]
    for x,y in fit:
        z,s=norm(x)
        d=torch.cat([z,y/s],1)
        rows.append(d.T.double()@d.double()/len(d))
    return torch.stack(rows).mean(0)

def split(plan):
    # Time window and radial distance. Never split a tied radius or lag.
    r=np.linalg.norm(plan[:,:2]-9.5,axis=1)
    t=1.5-plan[:,2]
    v=np.unique(t)
    mid=v[len(v)//2]
    early=t>=mid
    thresholds=np.unique(r)[1:]
    far=min((r>=u for u in thresholds),key=lambda m:abs(m.mean()-.5))
    for q in (early,far):
        if np.all(q)or np.all(~q):raise ValueError("constant partition")
    return early,far

def conditional(g,mask,ridge=.004):
    n=len(mask)
    obs=torch.tensor(mask,device=g.device)
    ii=obs.nonzero().ravel()
    gg=g[ii][:,ii]
    K=gg+ridge*torch.eye(len(gg),device=g.device)
    D=g[ii,n:]
    A=torch.cat((D,torch.ones_like(D[:,:1])),1)
    X=torch.linalg.solve(K,A)
    B=X[:,:-1]
    q=X[:,-1:]
    out=torch.zeros((n,D.size(-1)),dtype=g.dtype,device=g.device)
    out[ii]=B-q*(B.sum(0)/q.sum())
    return out

def decompose(plan,g):
    whole=conditional(g,np.ones(len(plan),bool))
    blocks=[whole]
    for q in split(plan):
        a,b=conditional(g,q),conditional(g,~q)
        # Common part k, signed contrast a-b, and non-additive complement.
        # The two innovations are k-a and k-b.
        blocks.extend((a-b,whole-a-b))
    return torch.stack(blocks).float()

def tables(plan,g):
    m=decompose(plan,g)
    h=g[:75,:75].float()
    U=laws.dct().to(h.device)
    e=(m@U).transpose(1,2)
    v=((e@h)*e).sum(-1).clamp_min(1.e-6).sqrt()
    return m.transpose(1,2).flatten(0,1).T.cpu(),v.cpu()

class Retarded(nn.Module):
    def __init__(self,plan,g,group,kind="Resolved",h=192,depth=4):
        super().__init__()
        self.kind=kind
        self.group=group
        obs,out,sign=coherence.legs(plan,group)
        s=self.size=obs.shape[1]
        gram=g[:75,:75]
        past,_=innovation.increments(plan,gram,"Causal")
        after,_=innovation.increments(plan,gram,"Reverse")
        other,_=innovation.increments(plan,gram,"All")
        # Preserve in-phase and quadrature information in separate channels.
        views=torch.stack([past,after,other],0)
        W,V=tables(plan,g)
        register(self,dict(table=W,energy=V,basis=laws.dct(),rate=orbit.rates(plan),
            contrast=views.transpose(1,2).flatten(0,1).T.cpu(),
            mat=obs.view(-1,75).T,mask=obs.abs().sum(-1),out=out,inv=out.argsort(1),sign=sign))
        self.proj=nn.Linear(4*s+80+10,h)
        self.layers=nn.ModuleList([coherence.Pool(h,kind!="Local")for _ in range(depth)])
        self.finish=nn.Linear(h,16)
        self.finish.bias.data.zero_()
        self.finish.weight.data.mul_(.1)
        self.mix=nn.Parameter(torch.full((16,),.25))
    def evidence(self,z):
        n=len(z)
        a=(z@self.table).view(n,5,16)
        freq=a@self.basis
        scale=(.07+self.energy)
        filtered=(freq/scale)@self.basis.T
        return a,filtered
    def components(self,z):
        L=self.group
        a,t=self.evidence(z)
        r=rms(z@self.rate)
        d=rms(z[:,:8]-z[:,8:16])
        y=(z@self.contrast).view(len(z),3,75)
        e=rms(y)
        past,future,other=(y/(e+.06)).unbind(1)
        energy=torch.cat([r,d,e[:,:,0]],-1)
        local=torch.cat((energy,.25*energy.log()),-1)
        odd=(past-future)*.70710678
        even=(past+future+other)*.57735027
        if self.kind=="NoOdd":odd=odd*0
        if self.kind=="NoBand":t=t*0
        elif self.kind=="NoDelay":t=t.clone();t[:,1:3]=0
        elif self.kind=="NoRange":t=t.clone();t[:,3:]=0
        u=torch.stack([z,odd,even],1)
        rows=(u@self.mat).view(len(z),3,L,self.size).transpose(1,2).flatten(2)
        # Local outputs appear in canonical coordinates at input,
        # with the inverse permutation before reduction at output.
        v=t[:,None].expand(-1,L,-1,-1)
        ids=self.inv
        hidden=v.gather(3,ids[None,:,None].expand(len(z),-1,5,-1))*self.sign[None,:,None,None]
        x=self.proj(torch.cat((rows,self.mask.expand(len(z),-1,-1),
               hidden.flatten(2),local[:,None].expand(-1,L,-1)),2))
        for layer in self.layers:x=layer(x)
        delta=(self.finish(x)@self.basis.T).gather(2,self.out[None].expand(len(z),-1,-1))
        core=((a[:,0]@self.basis)*self.mix)@self.basis.T
        if self.kind=="NoBand":core=core*0
        parts=core[:,None]+delta*self.sign[None,:,None]*(r+.002)[:,None].pow(.73)
        return parts.mean(1),parts,torch.ones_like(parts)*(1/L)
    def forward(self,z):return self.components(z)[0]
