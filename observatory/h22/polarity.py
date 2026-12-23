"""Distinguish a signed response from a preferred direction in the training law.

Decompose an unrestrained forecast into its even and odd parts under
reflection of the standardized trace. A sign likelihood inferred from a
single observed trace determines how to transport the even field to a
population with unknown global polarity. No absolute test level is used.
"""
import torch
from torch import nn
from . import sector as S,balance as V,reveals as R
from ..h15 import operator
from ..h15.source import norm,rms

RULES=("Polarity","Symmetric","Even","Positive","LatentSign","NoSign","MetricSign",
       "ShuffledSign","PassiveSign","FullSign","RobustSign","BlindSign","LearnedSign")

@torch.no_grad()
def likelihood(fit):
    # Matched linear scores for the two possible signs of the complete
    # trace. No spatial or temporal phase is discarded in this score.
    weights=[]
    for x,_ in fit:
        v,_=norm(x.double())
        a=v.mean(0)
        cov=v.T@v/len(v)-a[:,None]*a[None,:]
        b=torch.linalg.solve(cov+.019*torch.eye(75,device=x.device,dtype=v.dtype),a)
        weights.append(b-b.mean())
    return torch.stack(weights,1).float()

def quotient(plus,minus):
    odd=(plus-minus)*.5
    even=(plus+minus)*.5
    return odd,even

def link(odd,even,q):
    return odd+q*even

def posterior(a,u):
    # E[sign | measurement] under an equal-frequency reflection
    # experiment with component likelihood ratio exp(2a).
    return (a.tanh()*u).sum(1,keepdim=True)

class Reader(S.Model):
    def __init__(self,mode,data,kind="Polarity",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data["fit"],"Sector",h,k,depth)
        self.variant=kind
        del self.map
        self.out=nn.Linear(h*4,500)
        self.out.weight.data.mul_(.12)
        self.out.bias.data.zero_()
        operator.register(self,dict(witness=likelihood(data["fit"])))
        self.confidence=nn.Sequential(nn.Linear(52+16,64),nn.SiLU(),nn.Linear(64,34))
        self.confidence[-1].weight.data.mul_(.14)
        self.confidence[-1].bias.data.zero_()
        self.resolution=nn.Linear(75,16,bias=False)
        self.resolution.weight.data.mul_(.14)

    def stage(self,z):
        # x and -x are centered contrasts about their own observed mean.
        q=torch.cat((z,-z))
        x,info,rate=self.coordinates(q)
        p,a,b=self.routing(info)
        h=S.lifted(x,2.*a)
        for layer in self.layers:h=torch.cat([layer(h[:,:8]),layer(h[:,8:])],1)
        y=self.out(V.lift(h,b))
        v=y.gather(2,self.order.expand(len(q),-1,-1))*self.sign[None,:,None]
        f=((1.-p)*v[:,:8].mean(1)+p*v[:,8:].mean(1))*rate
        plus,minus=f.chunk(2,0)
        return (*quotient(plus,minus),info[:len(z)])

    def infer(self,z,info):
        v=z@self.witness
        if self.variant=="ShuffledSign":v=v.roll(7,1)
        if self.variant=="BlindSign":v=v*0.
        # info contains only norms and quadratic functions, hence is
        # invariant to reflection. The arguments of tanh are odd.
        scores=info[:,20:36]+.52*info[:,36:]
        scale=self.confidence(torch.cat((info,.24*torch.log1p(v.abs())),1))
        adapt,loggain,aux=scale.split((16,16,2),1)
        change=self.resolution(z)
        a=v*torch.exp(1.8*loggain.tanh())+change
        u=(1.75*scores+adapt).softmax(1)
        if self.variant=="MetricSign":
            a=v+0.*a
            u=(1.75*scores).softmax(1)+0.*u
        estimate=posterior(a,u)
        trusted=aux[:,:1].sigmoid()
        # The unsymmetrized control corresponds to eta=1. A learned
        # prior on the native orientation allows an even contribution.
        q=trusted+(1.-trusted)*estimate
        if self.variant in ("LatentSign","MetricSign","RobustSign","ShuffledSign","BlindSign"):
            q=estimate+trusted*0.
        if self.variant in ("Positive","PassiveSign"):q=q*0.+1.
        if self.variant=="LearnedSign":q=trusted+0.*estimate
        if self.variant in ("Symmetric","NoSign"):q=q*0.
        return q,estimate,aux[:,1:2]

    def decode(self,z):
        odd,even,info=self.stage(z)
        q,raw,logit=self.infer(z,info)
        f=link(odd,even,q)
        if self.variant=="Even":f=even+0.*f
        if self.variant=="FullSign":f=link(odd,even,q+.27*logit.tanh()*(1.-q.abs()))
        if self.action=="carrier":f=odd+even
        if self.action=="balanced":f=link(odd,even,raw)
        if self.action=="odd":f=odd
        return f,odd,even,raw

    def read(self,z):return self.decode(z)[0]

def objective(m,z,y,n):
    f,odd,even,raw=m.decode(z)
    rate=rms(z[:,:8]-z[:,8:16])
    def loss(a):
        t=R.joint_error(a[:,m.central],y[:,:16],rate)
        v=a[-n:].reshape(n,5,100)
        b=y[-n:,16:516].reshape_as(v)
        r=rate[-n:,None]
        return t+.29*R.joint_error(v,b,r)+.0725*R.joint_error(v[:,2:]-v[:,1:-1],b[:,2:]-b[:,1:-1],r)
    e=loss(f)
    if m.variant in ("Positive","Symmetric","Even","LearnedSign"):return e
    # Every clean training draw and its reflected version supply a
    # binary log-loss for the ORIENTATION prior, not the target sign.
    side=-torch.log(.50001+.5*raw)
    if m.variant=="PassiveSign":return e+.035*side.mean()
    if m.variant=="NoSign":return e+.15*loss(odd+even)
    if m.variant=="RobustSign":
        # Also retain the ability to forecast with the native prior.
        return e+.31*loss(odd+even)+.06*side.mean()
    return e+.15*R.joint_error((odd+even)[:,m.central],y[:,:16],rate)+.035*side.mean()
