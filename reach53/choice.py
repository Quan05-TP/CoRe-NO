"""Acquire using conditional contrasts across latent regimes, with exterior pilots only.

Infer the posterior contribution of each regime to the amount a prediction
would move, then compare the conditional gains per unit of motion. The six
training alternatives come from the same simulated reality. All regime and
alternative labels are removed for deployment.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .aperture import N,NAMES,COMMON
from .frontier_policy import build as reference,objective as ref_loss
from .horizon_policy import LENGTH
from .operator import dense

STRATA=4
ARMS=("Fraction","Unpenalized","Aggregate","NoOpposite","OnlyMotion","Regime","Relative","Pooling")
REF=("Exchange","Both","Paired","Direct","Win","Pooled","Movement","Summary")
POLICY=ARMS+REF
TAIL=2*N+1
FIELDS=36+27+9+6


def magnitude(x):return x.square().mean(-1,True).clamp_min(1.e-16).sqrt()


def features(q,opposite=True):
    assert q.ndim==2 and q.shape[1]==LENGTH
    x=q[:,:27].reshape(-1,3,9)
    z=x-x.mean((1,2),keepdim=True)
    z=z/magnitude(z.flatten(1))[:,None]
    # On each face there are two adjacent rays, plus one asymmetric landmark.
    w=z[:,:,:8].reshape(-1,3,4,2)
    v=z[:,1:]-z[:,:-1]
    a=v[:,1]-v[:,0]
    speed=magnitude(v.flatten(1))
    d=v/speed[:,None]
    u=(w[:,2]+w[:,1])*.5
    h=d[:,1,:8].reshape(-1,4,2)
    j=(a[:,:8]/speed).reshape(-1,4,2)
    channels=[]
    for f in (u,h,j):
        r=f.mean(-1)
        s=f[:,:,1]-f[:,:,0]
        channels+=[r,s]
    c=torch.stack(channels,1)
    # Gram, signed opposite and angular differences. Averaging over faces
    # before projection makes these summaries invariant to quarter turns.
    m=magnitude(c).clamp_min(.0001)
    b=c/m
    across=b.roll(2,-1)
    gram=(b@b.transpose(1,2))*.25
    long=(b@across.transpose(1,2))*.25
    if not opposite:long=0.*long
    # Nine absolute contrasts include the landmark. Its value is observed.
    crest=torch.cat([q[:,27:28]*.5,speed.log()*.25,
                     magnitude(a/speed).log()*.25,(d[:,1]*d[:,0]).mean(1,True),
                     (z[:,2]*d[:,1]).mean(1,True),magnitude(z[:,2]-z[:,1]).log()*.25,
                     z[:,:,8].abs()],1)
    # Use both within-side and opposite even-even, odd-odd couplings.
    return torch.cat((gram.flatten(1),long[:,:3].flatten(1),long[:,3:,3:].flatten(1),
                      crest,m.squeeze(-1).log()*.25),1).clamp(-9.,9.)


class Value(nn.Module):
    def __init__(self,name,d=160):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.h=dense(FIELDS,d,d)
        self.r=dense(d,d,d)
        self.out=nn.Linear(d,STRATA*(1+2*(N-1))+N+1)

    def path(self,q):
        x=self.h(features(q,self.name!="NoOpposite"))
        t=self.out(x+self.r(x))
        env,score=t[:,:-N-1].reshape(-1,STRATA,2*N-1),t[:,-N-1:]
        post=env[:,:,0]
        align=env[:,:,1:N]
        scale=F.softplus(env[:,:,N:]-2.)
        return post,align,scale,F.softplus(score-1.)

    def scores(self,q):
        post,a,b,c=self.path(q)
        w=post.softmax(1)
        if self.name=="Regime":w=F.one_hot(post.argmax(1),STRATA).to(a.dtype)
        if self.name in ("Aggregate","Pooling"):w=w*0.+1./STRATA
        if self.name=="OnlyMotion":gain=b
        elif self.name=="Pooling":gain=a
        else:gain=b*a.tanh()
        mean=(gain*w[:,:,None]).sum(1)
        # A lower bound over a chi-square neighborhood of the inferred
        # posterior. It protects only against reweighting the assumed regimes.
        deviation=(((gain-mean[:,None]).square()*w[:,:,None]).sum(1)+1.e-14).sqrt()
        if self.name in ("Fraction","NoOpposite","Relative"):mean=mean-.55*deviation
        if self.name=="Relative":mean=mean/(b*w[:,:,None]).sum(1).clamp_min(1.e-6)
        return torch.cat((mean[:,:1]*0.,mean),1),c[:,:N]/c[:,N:].clamp_min(1.e-6)

    def forward(self,q):return self.scores(q)[0].argmax(1)


def build(name):return Value(name)if name in ARMS else reference(name)


def objective(net,z,weight=.36):
    if net.name in REF:
        # Restore binary stratum encoding for the old two-stratum reference.
        return ref_loss(net,torch.cat([z[:,:LENGTH],(z[:,LENGTH:LENGTH+1]>=2).float(),z[:,LENGTH+1:]],1),weight)
    post,a,b,c=net.path(z[:,:LENGTH])
    s=z[:,LENGTH].long()
    y=z[:,LENGTH+1:LENGTH+N+2]
    move=z[:,LENGTH+N+3:LENGTH+2*N+2]
    delta=y[:,:1]-y[:,1:N]
    t=(delta/move.clamp_min(1.e-8)).clamp(-1.,1.)
    ce=F.binary_cross_entropy_with_logits(2.*a,((t+1.)*.5)[:,None].expand_as(a),reduction="none")
    score=move[:,None]*ce
    if net.name=="Pooling":score=(a-delta[:,None]).square()
    mixture=F.one_hot(s,STRATA).float()
    if net.name in ("Pooling","Aggregate"):mixture=mixture*0.+1./STRATA
    part=score+.15*(b-move[:,None]).square()
    return (part.mean(-1)*mixture).sum(1).mean()+.007*F.cross_entropy(post,s)+.08*(y-c).square().mean()
