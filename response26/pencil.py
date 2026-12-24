"""Source-only observer of a signed response in a finite trace space.

The physical outputs are tied to observable moments. No arbitrary
latent wave pole, and no test quartet at evaluation. Each generalized
normal equation uses only training records, inside the training clock.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import strong as A, response as D
from . import harmonic as V, sibling as S

C,O,I,T=V.C,V.O,V.I,V.T
KINDS=("Solve","Marginal","Control","Paired","Linear","NoBank","Single",
       "Mean","Relative","Fast","Slow","Capped","Hard","NoHeat","Smooth",
       "Shift","Pure","Conditional","Band","Phase","Free","Unit","Mixed",
       "Short","Velocity","Power","Projection","Frozen","Only","Activity")


def features(x,table,diff,flip,kind):
    level=x.mean(-1,keepdim=True)
    b=((level-.244)*19.).sigmoid()
    d=x-.5*b
    s=(d.square().mean(-1,keepdim=True)+.000025).sqrt()
    v=(d@diff)
    t=(v.square().mean(-1,keepdim=True)+.000001).sqrt()
    a=((x[:,:8]-x[:,8:16]).square().mean(-1,keepdim=True)+1.e-7).sqrt()
    w=(.11*s.square()+a.square()+.000004).sqrt()
    f=1.-2.*b[:,None]*flip
    z=O.project(d/s,table)*f
    u=O.project(v/t,table)*f
    if kind=="Fast":
        w=.85*a+.15*w
    if kind in ("Capped","Activity"):
        w=w/(1.+(.35*b*s/(a+.1*t)).square()).sqrt()
    if kind=="Slow":
        w=s*.36
    scale=torch.cat([b,torch.log(20.*s),torch.log(t/s),torch.log(a/s),torch.log(40.*w),
                     t/s,a/s,torch.log(40.*t)],1)
    # The envelope is multiplied back into each feature before regression.
    z0=z*s[:,None]*20.
    u0=u*t[:,None]*25.
    if kind in ("Velocity","Fast","Capped","Activity"):
        z0=z*w[:,None]*22.
    if kind=="Power":
        u0=u*w[:,None]*25.
    if kind in ("Unit","Mixed","Relative"):
        z0,u0=z,u
    if kind in ("Fast","Velocity"):
        u0=u*a[:,None]*25.
    v=torch.cat([z0,u0],-1)
    return z,u,v,scale,f,w*40.


def basis(device,mode):
    pos,restore=O.grid(mode)
    return (torch.as_tensor(pos,device=device),
            torch.as_tensor(restore,device=device),
            torch.as_tensor(D.D(mode),device=device,dtype=torch.float64),
            torch.tensor([0.,0.,1.,1.],device=device,dtype=torch.float64).view(1,4,1))


def summaries(rows,kind,frame):
    pos,restore,diff,flip=frame
    gram=torch.zeros(4,328,328,dtype=torch.float64,device=pos.device)
    # Sample complete starts spread throughout the same study partition.
    step=max(1,len(rows)//49152)
    for a in rows[::step][:49152].split(1536):
        r=a.flatten(0,1).double()
        x=r[:,:75]
        z,u,psi,scale,f,w=features(x,pos,diff,flip,kind)
        y=r[:,75:]*40.
        y=torch.gather(y[:,None].expand(-1,4,-1),2,restore[None].expand(len(x),-1,-1))*f
        if kind in ("Unit","Mixed","Relative"):
            if kind=="Relative":
                y=y/w[:,None]
            else:
                psi=psi*w[:,None]
        # Quartet changes of the oriented observation dictionary,
        # not the dictionary evaluated on differences.
        v=torch.cat([psi,y],2)
        n,j,_=v.shape
        v=C.contrast(v.reshape(n,-1)).reshape(n//4,4,j,-1).transpose(0,1).reshape(4,n,-1)
        gram+=v.transpose(1,2)@v
    return gram/(4*len(rows[::step][:49152]))


def diagonalize(G,kind):
    # Each Hadamard channel contributes a positive semidefinite moment.
    e=G[:,168:,168:].diagonal(dim1=1,dim2=2).mean(1).clamp_min(.00025)
    ratio=(e[0]/e).clamp(.1,150.)
    if kind=="Smooth":
        ratio=ratio.sqrt()
    if kind=="Mean":
        ratio=ratio*0.+1.
    if kind=="Paired":
        ratio=ratio*0.+16.
    if kind=="Hard":
        ratio=ratio*3.
    ratio[0]=1.
    def frame(g):
        v,u=torch.linalg.eigh(g)
        r=v.mean().clamp_min(1.e-9)*.002
        return (u*(v.clamp_min(0.)+r).rsqrt())@u.T
    def solve(g):
        w=frame(g[:168,:168])
        v=g[:168,168:]
        return w@(w@v),w
    q=G.sum(0)
    h=(G*ratio[:,None,None]).sum(0)
    base,_=solve(q)
    direct,w=solve(h)
    # Sibling projection in the trace metric. The gain bounds the
    # amount of each direction recoverable by a linear trace.
    V0=h[168:,168:]
    inv=frame(V0)
    rho,b=torch.linalg.eigh(inv@h[168:,:168]@direct@inv)
    gain=rho.clamp(0.,1.)
    damp=gain/(gain+.055)
    project=inv@(b*damp)@b.T@torch.linalg.inv(inv)
    if kind=="Projection":
        direct=direct@project
    # Sqrt whitening in the observed paired metric. Scale back to
    # ordinary RMS to avoid dependence on a summation convention.
    a=((w@q[:168,:168]@w).diagonal().mean()+.001).rsqrt()
    return torch.cat((base,direct,w*a),1)


def compute(data,mode,kind):
    frame=basis(data[0].device,mode)
    grams=torch.stack([summaries(r,kind,frame) for r in data])
    p=(grams[0]+grams[1])*.5
    h=grams[2]
    if kind in ("Single","NoHeat"):
        p=h=grams.mean(0)
    return torch.stack([diagonalize(v,kind) for v in (p,h)]).float()


class Pencil(A.Mirror):
    def __init__(self,kind,mode,white,metrics,d=384):
        super().__init__("Symmetric",mode,white)
        self.kind=kind
        self.register_buffer("diff",torch.tensor(D.D(mode),dtype=torch.float32))
        self.register_buffer("metrics",metrics)
        self.register_buffer("chart",V.windows().T.contiguous())
        self.read[0]=nn.Linear(432,d)
        self.probe=nn.Sequential(nn.Linear(d+80,224),nn.SiLU(),nn.Linear(224,9))
        self.modulation=nn.Sequential(nn.Linear(d,384),nn.SiLU(),nn.Linear(384,320))

    def bank(self,v,gate,w):
        r=v.flatten(0,1)
        q=self.metrics.permute(1,0,2).reshape(168,-1)
        left,right=(r@q).view(len(v),4,2,-1).unbind(2)
        a,b,g=((1.-gate)*left+gate*right).split((160,160,168),-1)
        if self.kind=="Relative":
            a,b=a*w[:,None],b*w[:,None]
        return a,b,g

    def response(self,x):
        k=self.kind
        z,u,v,scale,f,w=features(x,self.map,self.diff,self.flip,k)
        a,b,g=self.bank(v,scale[:,None,:1],w)
        mask=self.mask.expand(len(x),-1,-1)
        if k in ("NoBank","Control"):
            g=g*0.
        if k=="Control":
            a,b=a*0.,b*0.
        h=self.read(torch.cat([z,z@self.white,u,mask,scale[:,None].expand(-1,4,-1),g[:,:,:88]],-1))
        # A finite response anchored at each physical distance and time.
        t=self.out(h)*w[:,None]
        prior=a*.38+b*.62
        if k=="Marginal":
            prior=a
        if k=="Only":
            prior=b
        correction=b-a
        if k in ("Control","NoBank","Linear"):
            prior=prior*0.
        gate=self.modulation(h)
        g1,g2=gate.chunk(2,-1)
        if k in ("Control","NoBank","Linear","Marginal","Frozen"):
            g1,g2=g1*0.,g2*0.
        if k=="Linear":
            t=t*0.
            prior=b
        dynamic=.55*((prior@self.chart)*g1+(correction@self.chart)*g2)@self.chart.T
        def restore(y):
            return torch.gather(y,2,self.restore[None].expand(len(y),-1,-1))*f
        direct=restore(t+prior)
        views=direct+restore(dynamic)
        p=views.mean(1)
        base=direct.mean(1)
        def roi(t):
            return t.detach().index_select(-1,self.core)
        r=roi(p)
        spread=(roi(views)-r[:,None]).square().mean(1)
        shift=roi(restore(correction).mean(1))
        q=self.probe(torch.cat([h.detach().mean(1),r,r.abs(),spread,shift,shift.abs()],1))
        return p,q,base,views

    def forward(self,x):
        p,q,m,v=self.response(x)
        return p,torch.cat([q,m,v.flatten(1)],1)

    def variants(self,x):
        p,q,m,v=self.response(x)
        return {"base":m,"half":.5*(m+p),"double":2*p-m}


def objective(p,y,q,net):
    s,m,v=q.split([9,160,640],1)
    k=net.kind
    a,b=D.contrast(p),D.contrast(y)
    c=net.core
    e,t=a.detach().index_select(2,c),b.index_select(2,c)
    ok=(e-t).square().mean(2)<t.square().mean(2)
    prob=nn.functional.binary_cross_entropy_with_logits(
           s[:,6:].reshape(-1,4,3),ok[:,None].expand(-1,4,-1).float())
    score=C.objective(p,y,s[:,:6],net,pair=False)+.044*prob
    value=D.ratio(a,b,c,k,1)
    tag=.24 if k in ("Hard","Activity","Mixed") else .145
    if k=="Mean":
        tag=0.
    if k=="Short":
        tag=.075
    anchor=(v.reshape(-1,4,160)-y[:,None]).square().mean(-1)
    return score+tag*value.mean()+.13*(anchor+.005).sqrt().mean()


def build(mode,kind,data):
    k=kind.split(".")[-1]
    if k not in KINDS:
        raise ValueError(k)
    white=torch.zeros(84,84) if data is None else O.design(data,mode)
    metrics=torch.zeros(2,168,488) if data is None else compute(data,mode,k)
    return Pencil(k,mode,white,metrics),objective
