"""Conditional ordered innovations for a hidden strip.

Each triangular structural equation operates on the *error* in a signed
physical coefficient, not on a private representation with a free basis.
The mean and conditional law are inferred from one sensor history.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import strong as A
from . import conditional as B
K,O,I,M,L,E,C,D,F=B.K,B.O,B.I,B.M,B.L,B.E,B.C,B.D,B.F

KINDS=("Ordered","Scalar","NoPhase","NoBand","NoPair","Wrong","NoClock",
       "NoTransport","NoWeight","Lead","Ablate","NoBank","NoShape","NoRate",
       "Local","Early","NoVariance","One","Dense","Sparse","Heavy","Symmetric",
       "Detached","Margin","Native","Cross","Energy","Normalized","Narrow",
       "Partial","Strong","Thin","Wide","Core","Even","Center","Joint","Direct",
       "Exact","Dry","Depth","Back","Reversed","Tilt","Hybrid","Long","Pair",
       "NoMix","Hard","NoGate","Fixed","Low","Late","Shrink","Scale","Weak")


def schedule(name):
    width,blocks=384,4
    if name=="Thin":
        width,blocks=320,4
    if name=="Narrow":
        width,blocks=256,5
    if name=="Wide":
        width,blocks=448,4
    if name=="Depth":
        width,blocks=320,6
    return width,blocks


def local_key(k):
    if k in ("Lead","NoShape","NoRate"):
        return "Pair"+k
    if k in ("Local","Center"):
        return k
    return "PairRate"


class Model(A.Mirror):
    def __init__(self,name,mode,w,d,data):
        super().__init__("Symmetric",mode,w)
        self.mode=mode
        self.name=name
        self.lag=K.J.locations(mode)[1]
        self.register_buffer("parts",d)
        self.register_buffer("stencil",torch.as_tensor(K.stencil(mode)))
        self.register_buffer("chart",E.V.windows())
        self.synchronous=L.Present(mode,local_key(name),data)
        self.use_bank=True
        width,blocks=schedule(name)
        if width==384:
            self.read[0]=nn.Linear(424,width)
        else:
            self.read=nn.Sequential(nn.Linear(424,width),*(C.Unit(width)for _ in range(blocks)),
                                    nn.LayerNorm(width),nn.Linear(width,384))
        self.probe=nn.Sequential(nn.Linear(384+96,224),nn.SiLU(),nn.Linear(224,9))
        self.edges=F.Transport("Alternate" if name=="Wrong" else name)
        self.variance=nn.Linear(384,160)
        # Width and residual variance are in fixed physical coordinates.
        self.register_buffer("profile",torch.tensor([1.35,.84,.66,.66]).view(1,1,4,1,1))
        self.register_buffer("frequency",torch.tensor([1.18,1.,.8,.58]).view(1,1,1,1,4))
        self.register_buffer("idx",torch.as_tensor(np.arange(160,dtype=np.int64).reshape(5,4,2,4)[:,(0,1,2,2)].copy().ravel()))
        self.register_buffer("spatial",self.chart.square().clone())
        self.register_buffer("scales",(.83*(self.frequency*self.profile)).expand(1,5,4,2,4).reshape(1,160).clone())

    def spectral(self,h):
        # Tie the innovation variances of the two quadratures. For a
        # circular law the pair transforms equivariantly under a phase shift.
        s=self.variance(h).index_select(-1,self.idx)
        l=2.7*torch.tanh(.46*s)
        if self.name=="NoVariance":
            l=l*0.
        return l,self.scales

    def bridge(self,x):
        t=F.timing(x,self)
        if self.name=="NoGate":
            return t*0.+1.
        return t

    def extract(self,x):
        u,f,amp,_=E.Net.descriptor(self,x)
        if self.name=="NoBank":
            u=torch.cat((u[:,:,:256],u[:,:,:168]),2)
        h=self.read(u)
        v=self.out(h)
        views=torch.gather(v,2,self.restore[None].expand(len(x),-1,-1))*f*amp[:,None]
        return views,amp,h

    def details(self,x):
        views,amp,h=self.extract(x)
        mean=views.mean(1)
        u=h[:,0] if self.name!="Symmetric" else h.mean(1)
        w=self.edges(u)
        log,v=self.spectral(u)
        t=self.bridge(x)
        scale=.55 if self.name!="Shrink" else .28
        local=self.synchronous(x).mean(1).repeat(1,4)*scale
        if self.name=="Ablate":
            local=local*0.
        p=t*mean+(1.-t)*local
        def roi(a):
            return a.detach().index_select(-1,self.core)
        spread=(roi(views)-roi(mean)[:,None]).square().mean(1)
        # This is diagonal innovation power projected to physical values.
        # It is a feature, not the marginal posterior variance of a site.
        power=((v.square()*log.detach().exp())@self.spatial)*amp.square()
        z=torch.cat((h.detach().mean(1),roi(p),roi(p).abs(),spread,roi(mean),
                              roi(local),roi(power.log1p())),1)
        q=self.probe(z)
        return p,q,mean,views,w,log,amp,t,local

    def forward(self,x):
        p,q,m,v,w,l,a,t,r=self.details(x)
        return p,torch.cat([q,m,v.flatten(1),w,l,a],1)

    def variants(self,x):
        p,q,m,v,w,l,a,t,r=self.details(x)
        return {"base":m,"half":t*m+.5*(1.-t)*r,"hold":t*m,"local":r}


def relative(z,target,net):
    c=net.core
    def energy(q):
        return O.contrast(q).square().mean((1,3))
    r=energy(z.index_select(1,c))/energy(target.index_select(1,c)).clamp_min(.00008)
    r=r+.18*energy(z)/energy(target).clamp_min(.0002)
    return r


def confidence(p,y,s,c):
    a,b=D.contrast(p.detach()),D.contrast(y)
    z=(a-b).index_select(2,c)
    ok=z.square().mean(2)<b.index_select(2,c).square().mean(2)
    return nn.functional.binary_cross_entropy_with_logits(
        s[:,6:].reshape(-1,4,3),ok[:,None].float().expand(-1,4,-1))


def objective(p,y,q,net):
    name=net.name
    s,m,v,w,l,g=q.split((9,160,640,384,160,1),1)
    c=net.core
    event=confidence(p,y,s,c)
    # Only gradients to the probability head use the actual deployed event.
    # During native training, an atypical observation is still supervised.
    u=p if name=="Direct" else m
    target=C.score_terms(p.index_select(1,c),y.index_select(1,c))
    native=C.score_terms(u.index_select(1,c),y.index_select(1,c))
    prob=nn.functional.binary_cross_entropy_with_logits
    correction=.14*(prob(s[:,:5],target[:,:5])-prob(s[:,:5],native[:,:5]))
    v=v.reshape(-1,4,160)
    aux=((v-y[:,None]).square().mean(-1)+.005).sqrt().mean()
    out=C.objective(u,y,s[:,:6],net,pair=False)+.044*event+.13*aux+correction
    r=relative(u-y,y,net)
    weight=.32
    if name in ("Strong","Pair","Joint","Cross","Dense"):
        weight=.50
    if name=="Weak":
        weight=.16
    if name=="NoPair":
        weight=0.
    mix=.36 if name not in ("Even","Weak","Strong","Dense") else 0.
    out=out+.033*r[:,0].mean()+weight*((1.-mix)*r[:,1:].mean()+mix*r[:,1].mean())
    # The amplitude g is measured before any forecast. Its log-Jacobian
    # is independent of the trainable functions, including the edge head.
    z=(m-y)@net.chart.T
    if name=="Detached":
        z=z.detach()
    if name=="Fixed":
        g=g*0.+1.
    z=z/g
    if name in ("NoTransport","Scalar"):
        w=w*0.
    edge=net.edges.apply_edges(w,z)
    h=torch.cat([z[:,:32],z[:,32:]-edge],1)
    profile=net.scales
    inv=(-l).exp()/profile.square()
    innovation=(h.square()*inv+l).mean()+.045*w.square().mean()
    coefficient=.17
    if name=="Heavy":
        coefficient=.38
    if name=="Low":
        coefficient=.075
    if name=="NoTransport":
        coefficient=0.
    if name in ("Joint","Hybrid","Dense"):
        e=O.contrast(h).square().mean((1,3))
        s=O.contrast(z.detach()).square().mean((1,3)).clamp_min(.0002)
        innovation=.67*innovation+.33*(e/s)[:,1:].mean()
    return out+coefficient*innovation


def build(mode,kind,data):
    name=kind.split(".")[-1]
    if name not in KINDS:
        raise ValueError(name)
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Model(name,mode,w,d,data),objective
