"""Decision under ambiguity in the dynamics visible to the pilot.

Infer size-biased probabilities for strata learned from simulations, and
their distinct sets of adequate actions. An adversary can change the
stratum distribution after seeing a deterministic purchase. There is no
use of a stratum identifier at deployment.
"""
import torch
from torch import nn
from torch.nn import functional as F
from reach53.aperture import N
from reach53.horizon_policy import LENGTH
from reach53.choice import FIELDS,features
from reach53.path_policy import channel
from reach53.operator import dense
from .ambiguity_policy import pilot_features
from .layer65 import WIDTH,truth_column,amount,codebook,trace_errors,intervals
from . import layer65,layer67

PRIMARY="RegimeValue"
NEW=(PRIMARY,"BayesValue","FullShift","NoPilotTime","NoTypes")
CONTROL=(layer67.PRIMARY,)+layer67.CONTROL
LEARN=NEW+CONTROL
TYPES=4
DELTA=.15


def pessimistic(logits,book,eta=DELTA):
    # Different actions have different least favorable distributions.
    p=logits.logsumexp(2).softmax(1)
    q=logits.softmax(2)
    v=amount(q.flatten(0,1),book).reshape(len(p),-1,N)
    low,idx=v.min(1)
    avg=(p[:,None]@q).expand(-1,N,-1)
    worst=q.gather(1,idx[:,:,None].expand(-1,-1,q.size(2)))
    laws=(1.-eta)*avg+eta*worst
    return (1.-eta)*(p[:,None]@v).squeeze(1)+eta*low,laws


def certificate(prob,book):
    # The first 2*N values give benefit and harm at each action's own
    # least-favorable mixture. The last two give averages of diagnostics.
    a=layer65.certificate(prob,book)
    return torch.cat((a[:,:,:N].diagonal(dim1=1,dim2=2),
        a[:,:,N:2*N].diagonal(dim1=1,dim2=2),a[:,:,2*N:].mean(1)),1)


class Value(nn.Module):
    def __init__(self,name=PRIMARY,d=128):
        super().__init__()
        self.name=name
        self.count=1 if name=="NoTypes" else TYPES
        self.eta={"BayesValue":0.,"FullShift":1.}.get(name,DELTA)
        powers,book=codebook(N+1)
        self.register_buffer("powers",powers,persistent=False)
        self.register_buffer("book",book,persistent=False)
        self.local=dense(57,d,d)
        self.summary=dense(FIELDS+3,d,d)
        self.ring=dense(145,d,d)
        self.mid=dense(d,d,d)
        self.branch=dense(d,176,self.count*len(book))

    def path(self,x):
        assert x.ndim==2 and x.shape[1]==LENGTH
        if self.name=="NoPilotTime":x=torch.cat((x[:,18:27].repeat(1,3),x[:,27:]),1)
        u,s=channel(x,True)
        q=torch.cat((s[:,:1],s[:,1:2]*0.,s[:,2:]-s[:,1:2]),1)
        v=self.local(torch.cat((torch.cat((u,-u),0),q.repeat(2,1)),1))
        a,b=v.chunk(2,0)
        h=(a+b)*.5+self.ring(pilot_features(x))+self.summary(torch.cat((features(x),q),1))
        return self.branch(h+self.mid(h)).reshape(-1,self.count,len(self.book))

    def scores(self,x):
        return pessimistic(self.path(x),self.book,self.eta)


def factory(name):
    if name in NEW:return Value(name)
    assert name in CONTROL
    return layer67.factory(name)


def objective(net,z,weight=.36):
    if net.name not in NEW:return layer67.objective(net,z,weight)
    loss=trace_errors(z)
    mass,index=intervals(loss,net.powers)
    group=z[:,LENGTH:LENGTH+1].long() if net.count>1 else torch.zeros_like(index[:,:1])
    logits=net.path(z[:,:LENGTH])
    joint=logits.flatten(1).log_softmax(1)
    nll=-(joint.gather(1,index+group*len(net.book))*mass).sum(1)
    conditional=logits.gather(1,group[:,:,None].expand(-1,-1,len(net.book))).squeeze(1).softmax(1)
    width=mass.sum(1)
    target=(loss[:,-1:]-loss[:,:N])/width[:,None].clamp_min(1.e-24)
    diff=amount(conditional,net.book)-target
    pair=diff-diff.mean(-1,True)
    return (nll+width*(diff.square().mean(1)+5.*pair.square().mean(1))).mean()
