"""Triangular extension across disjoint rings of a permanently missing field.

Condition propagation paths on an observed trace. Each learned link acts
on signed time coordinates at one spatial scale. It maps from that scale
to the next finer, deeper region. The composing terms need not commute.
A unit triangular skip lets the same function class learn corrections at
all scales, even when an incoming direction is effectively unpredictable.
"""
import torch
from torch import nn
import numpy as np
from observatory.h15.source import rms,norm
from observatory.h15 import operator
from observatory.h22 import sector,balance,reveals,bank
from . import origin as O, evidence as E, transport as T

RULES=("Extend","ReverseTime","Rewire","BreakChain","NoAverage","NoHarmonic",
       "Naked","StrongLink","StaticLink","NoLocal","Exchange",
       "FlipLink","Opposite","NoDetail","NoLawLinks")


def rings():
    i,j=np.indices((10,10))
    r=np.minimum.reduce((i,9-i,j,9-j)).reshape(-1)
    loc=np.arange(500).reshape(5,100)
    v=[loc[:,r==k].reshape(-1)for k in range(3)]+[loc[:,r>=3].reshape(-1)]
    if not np.array_equal(v[-1][-16:],bank.CENTER):raise ValueError("axes")
    return tuple(torch.tensor(u)for u in v)


def frames(n,dtype=torch.double,device="cpu"):
    eye=torch.eye(n,dtype=dtype,device=device)
    a=torch.ones_like(eye)/n
    q=torch.tensor([[0.,1.,0.,-1.,0.],[0.,0.,-1.,0.,1.]],dtype=dtype,device=device)
    # Orthogonal split. Two signed quadratures and their complement.
    h=q.T@q*.5
    return torch.kron(h,eye),torch.kron(torch.eye(5,dtype=dtype,device=device),a)


def solve(x,y,ridge=.075,maximum=1.25):
    # Isotropic regularization in row energy units. This keeps the
    # bound and the fit invariant under any change of orthonormal basis.
    c=x.T@x
    g=x.T@y
    v=(c.diagonal().mean()*ridge).clamp_min(1.e-10)
    a=torch.linalg.solve(c+v*torch.eye(len(c),device=x.device,dtype=x.dtype),g)
    u,s,d=torch.linalg.svd(a,full_matrices=False)
    return (u*s.clamp_max(maximum)[None])@d


def restrict(a,kind):
    n,m=a.shape[0]//5,a.shape[1]//5
    h,g=frames(n,a.dtype,a.device)
    k,b=frames(m,a.dtype,a.device)
    if kind=="NoAverage":return a-g@a@b
    if kind=="NoDetail":return g@a@b
    if kind=="NoHarmonic":return a-h@a@k
    if kind=="Opposite":return a-2.*h@a@k
    if kind=="ReverseTime":
        order=torch.arange(len(a),device=a.device).view(5,n)[[0,4,3,2,1]]
        return a.index_select(0,order.flatten())
    if kind=="Rewire":
        idx=torch.randperm(n,generator=torch.Generator().manual_seed(33983+n)).to(a.device)
        return a.reshape(5,n,-1).index_select(1,idx).reshape_as(a)
    if kind=="FlipLink":return -a
    return a


@torch.no_grad()
def construct(data,kind):
    dev=data["fit"][0][0].device
    ids=[v.to(dev)for v in rings()]
    all_maps=[[]for _ in ids[1:]]
    for j in range(6,16):
        n=min(4096,len(data["fit"][j][0]))
        x=data["fit"][j][0][:n].double()
        f=data["aux"][j][:n].double()
        z,s=norm(x)
        speed=rms(z[:,:8]-z[:,8:16])
        r=f/s
        v=r/(.25*speed+.006+rms(r))
        for i,(outer,inner)in enumerate(zip(ids,ids[1:])):
            a=solve(v[:,outer],v[:,inner])
            all_maps[i].append(restrict(a,kind))
    out=dict(order_out=torch.cat(ids).argsort())
    for j,t in enumerate(ids):out[f"idx{j}"]=t
    for j,w in enumerate(all_maps):
        if kind=="Exchange":w=w[3:]+w[:3]
        out[f"link{j}"]=torch.cat(w,1).float()
    return out


def link(x,p,k):
    d=x@k
    return torch.bmm(p[:,None],d.view(len(x),p.shape[1],-1)).squeeze(1)


def flow(field,p,m,direction=1):
    # For the inverse use the *given*, never the reconstructed, parent.
    beta=.72
    if m.variant=="StrongLink":beta=.95
    if m.variant=="Naked":beta=0.
    v=[field[:,getattr(m,f"idx{i}")]for i in range(4)]
    branch=[v[0]]
    for i in range(3):
        parent=v[i] if direction==-1 or m.variant=="BreakChain" else branch[i]
        step=link(parent,p,getattr(m,f"link{i}"))
        branch.append(v[i+1]+direction*beta*step)
    return torch.cat(branch,1)[:,m.order_out]


class Extend(sector.Model):
    def __init__(self,mode,d,kind="Extend",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,d["fit"],"Sector",h,k,depth)
        self.variant=kind
        self.mode=mode
        del self.map
        self.out=nn.Linear(4*h,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        operator.register(self,E.make(mode,d["fit"]))
        operator.register(self,construct(d,kind))
        self.control=nn.Sequential(nn.Linear(52+16,72),nn.SiLU(),nn.Linear(72,11))
        self.control[-1].weight.data.mul_(.12)
        self.control[-1].bias.data.zero_()
        self.trust=nn.Sequential(nn.Linear(52+16+2*h+10,80),nn.SiLU(),nn.Linear(80,12))

    def map_state(self,z):
        x,info,rate=self.coordinates(z)
        w,a,b=self.routing(info)
        h=sector.lifted(x,2.*a)
        for layer in self.layers:h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        f=T.deorient(self.out(balance.lift(h,b)),self.order,self.sign,w)*rate
        prob=E.beliefs(z,self)[0]
        q=self.control(torch.cat((info,prob),1))
        # Exclude the first six endpoint-only sources. Include a null
        # action when no known dense simulator explains the observed trace.
        mass=prob[:,6:]
        prior=torch.cat([mass,prob[:,:6].sum(1,keepdim=True)],1)
        if self.variant=="StaticLink":q=q*0.
        if self.variant=="NoLawLinks":prior=prior*0.+1./11
        attention=(.66*(prior+.001).log()+q).softmax(-1)
        if self.variant=="NoLocal":attention=prior
        v=flow(f,attention[:,:10],self)
        return f,v,w,h,rate,info,prob,attention

    def estimate(self,z):
        f,v,w,h,r,info,p,mass=self.map_state(z)
        raw=f[:,self.central]
        a=v[:,self.central]
        c=a-raw
        qc=torch.cat((r,w,mass[:,-1:],mass.amax(1,keepdim=True),raw.mean(1,keepdim=True)/r,
          a.mean(1,keepdim=True)/r,rms(c)/r,rms(raw)/r,rms(a)/r,
          (raw*c).mean(1,keepdim=True)/(rms(raw)*rms(c)+.0001*r*r)),1)
        feat=torch.cat((info,p,h.mean(1),h.square().mean(1).clamp_min(1.e-8).sqrt(),qc),1)
        return v,self.trust(feat.detach()),f,mass
    def read(self,z):return self.estimate(z)[0]


def loss(m,z,y,n):
    v,c,f,p=m.estimate(z)
    r=rms(z[:,:8]-z[:,8:16])
    a=v[:,m.central]
    t=y[:,:16]
    e=reveals.joint_error
    pred=v[-n:].view(n,5,100)
    truth=y[-n:,16:516].reshape_as(pred)
    obj=e(a,t,r)+.29*e(pred,truth,r[-n:,None])
    obj=obj+.0725*e(pred[:,2:]-pred[:,1:-1],truth[:,2:]-truth[:,1:-1],r[-n:,None])
    u=O.other(v.detach().view(len(v),5,100)[:,-2,m.central-400],a.detach(),t)
    return obj+.028*((c[:,:6]-u).square().mean()+
        nn.functional.binary_cross_entropy_with_logits(c[:,6:],(u>0.).float()))
