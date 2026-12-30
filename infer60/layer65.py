"""Learn a conditional measure on sets of adequate purchases, not the outcome mode.

Use synthetic counterfactuals only. The seventh alternative is to declare
zero spatial contrast. It anchors the score and never buys a seventh layout.
"""
import torch
from torch import nn
import torch.nn.functional as F
from reach53.aperture import N,COMMON
from reach53.horizon_policy import LENGTH,norm,deviation
from reach53.choice import FIELDS,features
from reach53.path_policy import channel
from reach53.operator import dense
from .decision import TAIL
from . import ambiguity_policy as old

PRIMARY="LayerValue"
NEW=(PRIMARY,"NoFlatRung","BestRung","UnitMass","NoHistory")
CONTROL=("Regret","Tangent","Slack","Direct","Win","Exchange")
LEARN=NEW+CONTROL
WIDTH=TAIL+6*N+1


def codebook(n):
    powers=1<<torch.arange(n)
    masks=torch.arange(1,(1<<n)-1)[:,None]
    return powers,((masks & powers[None])!=0).float()


def intervals(loss,powers,name=PRIMARY):
    """Zero lengths at ties. Every positive interval has a unique sublevel set."""
    order,idx=loss.sort(1)
    mass=order.diff(dim=1)
    codes=powers[idx].cumsum(1)[:,:-1]-1
    if name=="BestRung":
        mass=mass*((mass>0).cumsum(1)==1)
    if name=="UnitMass":
        mass=mass/mass.sum(1,True).clamp_min(1.e-24)
    return mass,codes


def trace_errors(z):
    assert z.shape[1]==WIDTH
    return torch.cat((z[:,TAIL-N:TAIL],z[:,-1:]),1)


def amount(prob,book):
    # Fraction of possible utility captured by each action. For the
    # seven-outcome construction the last action is the flat reference.
    u=prob@book
    ref=u[:,N:] if book.shape[1]==N+1 else u.mean(1,True)
    return u[:,:N]-ref


class Layer(nn.Module):
    def __init__(self,name=PRIMARY,d=144):
        super().__init__()
        assert name in NEW
        self.name=name
        self.count=N+int(name!="NoFlatRung")
        powers,book=codebook(self.count)
        self.register_buffer("powers",powers,persistent=False)
        self.register_buffer("book",book,persistent=False)
        self.local=dense(57,d,d)
        self.summary=dense(FIELDS+3,d,d)
        self.ring=dense(145,d,d)
        self.mid=dense(d,d,d)
        self.output=nn.Linear(d,len(book))

    def path(self,x):
        assert x.ndim==2 and x.shape[1]==LENGTH
        if self.name=="NoHistory":
            x=torch.cat([x[:,18:27].repeat(1,3),x[:,27:]],1)
        u,s=channel(x,True)
        q=torch.cat((s[:,:1],s[:,1:2]*0.,s[:,2:]-s[:,1:2]),1)
        v=self.local(torch.cat((torch.cat((u,-u),0),q.repeat(2,1)),1))
        a,b=v.chunk(2,0)
        h=(a+b)*.5+self.ring(old.pilot_features(x))+self.summary(torch.cat((features(x),q),1))
        return self.output(h+self.mid(h))

    def scores(self,x):
        prob=self.path(x).softmax(1)
        return amount(prob,self.book),prob


def factory(name):
    if name in NEW:return Layer(name)
    assert name in CONTROL
    return old.factory(name)


def objective(net,z,weight=.36):
    if net.name not in NEW:return old.objective(net,z[:,:-1],weight)
    loss=trace_errors(z)[:,:net.count]
    widths,labels=intervals(loss,net.powers,net.name)
    logits=net.path(z[:,:LENGTH])
    logp=F.log_softmax(logits,1)
    nll=-(logp.gather(1,labels)*widths).sum(1)
    # A second strictly consistent target for every pairwise utility
    # contrast (smaller variance than supervising all 126 cells alone).
    v=amount(logp.exp(),net.book)
    target=amount(torch.zeros_like(logp).scatter_add_(1,labels,widths),net.book)
    mass=widths.sum(1,True)
    err=(v-target/mass.clamp_min(1.e-24)).square().mean(1)
    return (nll+3.*mass[:,0]*err).mean()


@torch.no_grad()
def certificate(prob,book):
    """Quantities under the learned size-biased law, not target guarantees.

    The final two columns are the mass of intervals admitting at least one
    paid response but no flat, and the mass admitting *only* flat.
    """
    assert book.shape[1]==N+1
    paid=book[:,:N]
    null=book[:,N:]
    helpful=paid*(1.-null)
    harmful=(1.-paid)*null
    bins=torch.cat((helpful,harmful,1.-null,1.-paid.amax(1,True)),1)
    return prob@bins


def truth_column(data):
    return norm(deviation(data[:,-16:].double())).float()[:,None]
