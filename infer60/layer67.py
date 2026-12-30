"""Size-biased utility supervised on source scenes, with mixture design features."""
import torch
from torch import nn
from reach53.aperture import N
from reach53.horizon_policy import LENGTH
from reach53.choice import FIELDS,features
from reach53.path_policy import channel
from reach53.operator import dense
from .ambiguity_policy import pilot_features
from .probe67 import Projection
from .layer65 import WIDTH,truth_column,certificate,amount,codebook
from . import layer66

PRIMARY="MarginalValue"
NEW=(PRIMARY,"WithinOnly","PriorOnly","NoProject","ProjectOnly")
# The H66 selector and all six decision baselines use the exact
# counterfactual errors from this reader, never labels from H66.
CONTROL=(layer66.PRIMARY,"LayerValue","Regret","Tangent","Slack","Direct","Win","Exchange")
LEARN=NEW+CONTROL


class Pilot(nn.Module):
    def __init__(self,name=PRIMARY,d=112):
        super().__init__()
        self.name=name
        self.look=Projection()
        powers,book=codebook(N+1)
        self.register_buffer("powers",powers,persistent=False)
        self.register_buffer("book",book,persistent=False)
        self.local=dense(57,d,d)
        self.summary=dense(FIELDS+3,d,d)
        self.ring=dense(145,d,d)
        self.mid=dense(d,d,d)
        self.plan=dense(10,40,16)
        self.combine=dense(d+16*N,144,len(book))

    def geometry(self,g,edge):
        self.look.geometry(g,edge)

    def path(self,x):
        assert x.ndim==2 and x.shape[1]==LENGTH
        info=self.look(x,fixed=self.name=="PriorOnly",same=self.name=="WithinOnly")
        if self.name=="NoProject":info=info*0.
        u,s=channel(x,True)
        q=torch.cat((s[:,:1],s[:,1:2]*0.,s[:,2:]-s[:,1:2]),1)
        v=self.local(torch.cat((torch.cat((u,-u),0),q.repeat(2,1)),1))
        a,b=v.chunk(2,0)
        h=(a+b)*.5+self.ring(pilot_features(x))+self.summary(torch.cat((features(x),q),1))
        h=h+self.mid(h)
        if self.name=="ProjectOnly":h=h*0.
        return self.combine(torch.cat((h,self.plan(info).flatten(1)),1))

    def scores(self,x):
        q=self.path(x).softmax(1)
        return amount(q,self.book),q


def factory(name):
    assert name in LEARN
    if name in NEW:return Pilot(name)
    return layer66.factory(name)


def objective(net,z,weight=.36):
    if net.name not in NEW:return layer66.objective(net,z,weight)
    loss=layer66.trace_errors(z)
    widths,labels=layer66.intervals(loss,net.powers)
    logits=net.path(z[:,:LENGTH])
    logp=logits.log_softmax(1)
    target=torch.zeros_like(logp).scatter_add_(1,labels,widths)
    mass=widths.sum(1,True)
    delta=amount(logp.exp(),net.book)-amount(target,net.book)/mass.clamp_min(1.e-24)
    pair=(delta-delta.mean(1,True)).square().mean(1)
    nll=-(target*logp).sum(1)
    return (nll+mass[:,0]*(6.*pair+delta.square().mean(1))).mean()
