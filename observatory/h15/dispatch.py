"""A source-conditioned innovation transform with a shared response core.

The ordering of the innovations is fixed. The exterior data determine
which equilibrium (mean), dynamic range, and correlation geometry should
be used. Learn a posterior on unlabeled training subpopulations from
discounted likelihood evidence. Pooled features pass through a single
common network. No simulator metadata at inference. The scalar field is
estimated on the offset/scale quotient in all methods unless raw units
are explicitly requested in a separate experiment.
"""
import math
import numpy as np
import torch
from torch import nn
from . import coherence,innovation,orbit,laws,retarded
from .source import rms,norm
from .operator import register

def bank(data,plan,partition="rate"):
    # Temporal variation is an observable proxy for propagation speed.
    # Partition the balanced training population, not individual archives.
    d=orbit.rates(plan).to(data[0][0].device)
    rows=[]
    for x,y in data:
        z,s=norm(x)
        yy=(y/s).clamp(-5.,5.)
        a=torch.cat([z,yy],1)
        f=(rms(z@d).log()-rms(z[:,:8]-z[:,8:16]).log()).squeeze(1)
        v=rms(z[:,:8]-z[:,8:16]).squeeze(1).log()
        h=torch.cat([f[:,None],v[:,None]],1)
        rows.append((a,h))
    features=torch.cat([h for a,h in rows],0)
    data=torch.cat([a for a,h in rows],0)
    # Three nearly equally populated temporal energy bands, each split by
    # the ratio of long-to-short variation. Never use source identities.
    def split(ids,col,n):
        return ids[features[ids,col].argsort()].tensor_split(n)
    idx=torch.arange(len(data),device=data.device)
    bins=[b for a in split(idx,1,3)for b in split(a,0,2)]
    grams=[data[j].T.double()@data[j].double()/len(j)for j in bins]
    pooled=sum(grams)/len(grams)
    H=torch.stack([.92*g+.08*pooled for g in grams])
    eye=torch.eye(75,device=H.device)
    K=H[:,:75,:75]+.007*eye
    B=H[:,:75,75:]
    P=torch.linalg.inv(K)
    u=P.sum(2,keepdim=True)
    mass=u.sum(1,keepdim=True)
    precision=P-u@u.transpose(1,2)/mass
    ld=torch.linalg.slogdet(K)[1]+mass.view(-1).log()
    beta=precision@B
    v=H[:,75:,75:]-B.transpose(1,2)@beta
    U=laws.dct().to(v.device).double()
    sd=(U.T@v@U).diagonal(dim1=1,dim2=2).clamp_min(1.e-8).sqrt()
    # Derive a bank of weighted innovations for the same 75 readings.
    past,rev=[],[]
    for g in H:
        past.append(innovation.increments(plan,g[:75,:75],"Causal")[0])
        rev.append(innovation.increments(plan,g[:75,:75],"Reverse")[0])
    a=torch.stack(past)
    b=torch.stack(rev)
    joint=torch.cat([precision,a,b,beta],2).float()
    return dict(kernel=joint.transpose(1,2).flatten(0,1).T.cpu(),
                logdet=ld.float().cpu(),noise=sd.float().cpu())

class Dispatch(nn.Module):
    def __init__(self,plan,data,group,kind="Soft",h=192,depth=4):
        super().__init__()
        self.kind=kind
        self.group=group
        M,out,sign=coherence.legs(plan,group)
        self.size=M.shape[1]
        self.experts=6
        register(self,dict(**bank(data,plan),basis=laws.dct(),rate=orbit.rates(plan),
            mat=M.view(-1,75).T,mask=M.abs().sum(-1),idx=out,inv=out.argsort(1),sign=sign))
        self.gate=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,18))
        self.gate[-1].weight.data.mul_(.1)
        self.gate[-1].bias.data.zero_()
        self.proj=nn.Linear(4*self.size+16+22,h)
        self.layers=nn.ModuleList([coherence.Pool(h,True)for _ in range(depth)])
        self.out=nn.Linear(h,16)
        self.out.bias.data.zero_()
        self.out.weight.data.mul_(.1)
    def identify(self,z):
        n=len(z)
        q,c,r,b=(z@self.kernel).view(n,6,-1).split((75,75,75,16),2)
        u=(z[:,None]*q).sum(-1).clamp_min(.00001)/74
        e=-.5*(74*u.log()+self.logdet)
        logprob=(e-e.amax(1,keepdim=True)).clamp_min(-60.)
        rate=rms(z@self.rate)
        a=rms(z[:,:8]-z[:,8:16])
        uncertainty=u.sqrt()@self.noise
        features=torch.cat([.075*logprob,.25*u.log(),.25*rms(b).log().squeeze(-1),
            .25*rate.log(),.25*a.log(),.25*rms(uncertainty).log(),.25*rms(z[:,:8]).log()],1)
        logits=self.gate(features).view(n,3,6)
        if self.kind=="Uniform":logits=logits*0
        else:logits=logits+.21*logprob[:,None]
        p=logits.softmax(-1)
        f=(p[:,0,:,None]*c).sum(1)
        h=(p[:,1,:,None]*r).sum(1)
        y=(p[:,2,:,None]*b).sum(1)
        if self.kind=="Blind":
            f=f*0;h=h*0;y=y*0;features=features*0
        if self.kind=="NoLaw":y=y*0
        return f,h,y,features,p,rate
    def components(self,z):
        f,h,y,features,p,rate=self.identify(z)
        n=len(z)
        g=self.group
        c=f/(rms(f)+.035)
        r=h/(rms(h)+.035)
        odd=(c-r)*.7071
        even=(c+r)*.7071
        if self.kind=="NoOdd":odd=odd*0
        a=torch.stack([z,odd,even],1)@self.mat
        inputs=a.view(n,3,g,self.size).transpose(1,2).flatten(2)
        est=y/(rms(y)+.028)
        pred=est[:,None].expand(-1,g,-1).gather(2,self.inv[None].expand(n,-1,-1))*self.sign[None,:,None]
        x=self.proj(torch.cat([inputs,self.mask.expand(n,-1,-1),
               features[:,None].expand(-1,g,-1),pred],2))
        for layer in self.layers:x=layer(x)
        v=(self.out(x)@self.basis.T).gather(2,self.idx[None].expand(n,-1,-1))
        v=v*self.sign[None,:,None]*(rate+.002)[:,None].pow(.73)
        w=torch.ones_like(v)/g
        return v.mean(1),v,w
    def forward(self,z):return self.components(z)[0]
