"""Pilot-only minimax regret in the distribution of counterfactual loss gaps."""
import torch
from torch import nn
from torch.nn import functional as F
from reach53.aperture import N,COMMON
from reach53.operator import dense
from reach53.choice import FIELDS,features
from reach53.horizon_policy import LENGTH
from reach53.path_policy import channel
from . import decision
from .decision import TAIL

PRIMARY="Regret"
NEW=(PRIMARY,"Neutral","WideShift","NoMass","NoTime","NoPair")
CONTROLS=decision.METHODS
CANDIDATES=NEW+CONTROLS
RADIUS=.24


def simplex(errors):
    gaps=(errors-errors.amin(1,True)).clamp_min(0.)
    mass=gaps.sum(1,True)
    norm=gaps/mass.clamp_min(1.e-30)
    return norm,mass


def targets(data):
    return simplex(data[:,TAIL-N:TAIL])


def unpack(raw):
    # Parameterize six conditional atoms on the regret simplex with a
    # free distribution on atoms. The resulting covariance is PSD.
    w=raw.logsumexp(2).softmax(1)
    a=raw.softmax(2)
    q=torch.bmm(a.transpose(1,2),a*w[:,:,None])
    m=q.sum(2)
    return m,q


def robust(m,q,rad):
    mu=m[:,:,None]-m[:,None,:]
    d=q.diagonal(dim1=1,dim2=2)
    z=d[:,:,None]+d[:,None,:]-2.*q
    spread=(z-mu.square()).clamp_min(0.).sqrt()
    # Self comparison has exactly zero loss gap by construction.
    bound=(mu+rad*spread).amax(2)
    return bound,spread


def pilot_features(x):
    """Contrasts around a common circle. No values from any extra block."""
    seq=x[:,:27].reshape(-1,3,9)
    past,previous,now=seq.unbind(1)
    gap=(x[:,27:28]-1.)
    channels=torch.stack((previous,previous-past,now-previous,now-2.*previous+past),1)
    u=channels[:,:,:8].reshape(-1,4,4,2)
    even,odd=u.mean(-1),u.diff(dim=-1).squeeze(-1)
    pair=torch.cat([even-even.mean(2,True),odd],1)
    amp=pair.square().mean(2,True).clamp_min(1.e-26).sqrt()
    t=pair/amp
    corr=t@t.transpose(1,2)*.25
    opposite=t@t.roll(2,2).transpose(1,2)*.25
    logsize=amp.squeeze(2).log()
    relative=(logsize-logsize[:,:1]).clamp(-16.,16.)
    extrema=t.abs().amax(2)
    return torch.cat([corr.flatten(1),opposite.flatten(1),relative,extrema,gap],1)


class Regret(nn.Module):
    def __init__(self,name,d=144):
        super().__init__()
        self.name=name
        self.state=dense(57,d,d)
        self.summary=dense(FIELDS+3,d,d)
        self.ring=dense(145,d,d)
        self.mid=dense(d,d,d)
        self.joint=nn.Linear(d,N*N)
        self.error=nn.Linear(d,N)

    def path(self,x):
        assert x.ndim==2 and x.shape[1]==LENGTH
        if self.name=="NoTime":
            x=torch.cat([x[:,9:18],x[:,9:]],1)
        u,s=channel(x,True)
        # Remove absolute amplitude from this context. Finite floors in
        # the shared feature path can still affect sub-resolution changes.
        q=torch.cat([s[:,:1],s[:,1:2]*0.,s[:,2:]-s[:,1:2]],1)
        z=torch.cat((u,-u),0)
        h=self.state(torch.cat((z,q.repeat(2,1)),1))
        h=(h[:len(x)]+h[len(x):])*.5
        h=h+self.ring(pilot_features(x))+self.summary(torch.cat((features(x),q),1))
        v=h+self.mid(h)
        return self.joint(v).reshape(-1,N,N),self.error(v)

    def scores(self,x):
        logits,risk=self.path(x)
        m,q=unpack(logits)
        radius={"Neutral":0.,"WideShift":.6}.get(self.name,RADIUS)
        if self.name=="NoPair":q=torch.diag_embed(m)
        value,_=robust(m,q,radius)
        return -value,(-2.*risk.clamp(-4.,4.)).exp()


def factory(name):
    if name in NEW:return Regret(name)
    assert name in CONTROLS
    return decision.model(name)


def objective(net,z,weight=.36):
    if net.name not in NEW:return decision.objective(net,z,weight)
    logits,risk=net.path(z[:,:LENGTH])
    q,s=targets(z)
    target=q[:,:,None]*q[:,None,:]
    m,v=unpack(logits)
    score=-(target*v.clamp_min(1.e-30).log()).sum((1,2))
    mean=(m-q).square().sum(1)
    if net.name=="NoPair":score=-(q*m.clamp_min(1.e-30).log()).sum(1)
    if net.name=="NoMass":s=(s>0.).float()
    a=z[:,LENGTH+1:LENGTH+1+N]
    y=z[:,LENGTH+1+N:LENGTH+2+N]
    total=a+y
    aux=F.binary_cross_entropy_with_logits(2.*risk,y/total.clamp_min(1.e-9),
                         reduction="none")*total
    return ((score+mean)*s.squeeze(1)).mean()+.0015*aux.mean()
