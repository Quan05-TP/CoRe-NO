"""Self-calibrate time-order evidence on the orbit of a single history.

The four complete frames of eight sensors induce 24 admissible
chronologies. Other readings are deliberately excluded from this
test. They may be used to estimate the signed interior change.
"""
from itertools import permutations
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from design43 import aperture as A,continuum as U
from . import witness as W


def positions():
    z,_=W.stencils()
    table=z[48:].reshape(4,8)
    perms=np.array(list(permutations(range(4))))
    assert len(np.unique(table))==32
    return torch.as_tensor(table[perms],dtype=torch.long)


def score_features(q):
    # q is centered across frames separately at each station.
    x=q-q.mean(1,True)
    # Learn both signed order projections and every pair of
    # frame correlations. Expose scale and shape of differences.
    z=x.flatten(1)
    z=z/A.rms(z)
    x=z.reshape(-1,4,8)
    a,b,c,d=x.unbind(1)
    g,h,i=b-a,c-b,d-c
    y=torch.stack((a,b,c,d,g,h,i,d-a,h-g,i-h,i-2.*h+g),1)
    scale=A.rms(y)
    t=y/(scale+.004)
    stats=t@t.transpose(1,2)
    return z,torch.cat([(scale.squeeze(2)+.001).log(),.125*stats.flatten(1)],1)


class Order(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("locations",positions())
        self.signed=nn.Linear(32,192,bias=False)
        self.form=nn.Linear(132,96)
        self.score=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,1))

    def forward(self,x,all_orders=False):
        n=len(x)
        if all_orders:
            v=x.index_select(1,self.locations.flatten()).reshape(-1,4,8)
        else:
            i=torch.randint(1,24,(n,3),device=x.device)
            j=torch.cat([i[:,:1]*0,i],1)
            index=self.locations[j].flatten(1)
            v=x.gather(1,index).reshape(-1,4,8)
        v=v-v[:,:1]
        z,features=score_features(v)
        a,b=self.signed(z).chunk(2,1)
        return self.score(self.form(features)+1.3*a.tanh()*b.tanh()).view(n,-1)

    def loss(self,x):
        return -self(x).log_softmax(1)[:,0].mean()


def rank(logits):
    # Count all ties including the original for a conservative test.
    return (logits>=logits[:,:1]-1.e-5).sum(1,True)


class Reader(U.Reader):
    def __init__(self,bank,key="Orbit",width=288,rank=320,fixed=None):
        super().__init__(bank,"NoLong",width,rank,fixed)
        self.kind=key
        self.order=Order()
        self.witness=W.Witness()
        self.learn=.84

    def acceptance(self,x):
        t=self.order(x,True)
        r=rank(t)
        log_odds=self.witness(x)
        weight=(log_odds+1.4).sigmoid()
        if self.kind=="Orbit":return (r<=2).to(x)
        if self.kind=="Quartile":return (r<=6).to(x)
        if self.kind=="Ordered":return (r<=2)*weight
        if self.kind=="Anchored":return (r<=4)*F.relu(2.*weight-1.)
        if self.kind=="Relax":return .21+.79*(r<=6).to(x)
        if self.kind=="Bypass":return weight
        if self.kind=="Prefer":
            return torch.where(r<=2,weight,log_odds.sigmoid().square())
        if self.kind=="Hybrid":
            return (log_odds+2.7-3.8*(r>2).to(x)).sigmoid()
        raise KeyError(self.kind)

    def estimate(self,x,raw,j):
        y,views,r=super().estimate(x,raw,j)
        if self.training:return y,views,r
        z=self.acceptance(x)
        prob=(z*r[:,:1].sigmoid()).clamp(.00001,.99999)
        risk=torch.cat([torch.logit(prob),z*r[:,1:]],1)
        return y*z,views*z[:,None],risk

    def loss(self,x,picks):
        return (super().loss(x,picks)+.021*self.order.loss(x[:,:67])
                +.03*self.witness.loss(x[:,:67],self.kind))
