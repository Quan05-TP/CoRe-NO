"""Test time propagation against a local mean that needs no arrow of time."""
import torch
from torch import nn
from torch.nn import functional as F
from design43 import aperture as A
from . import causal as C


def layout(order):
    p=A.layout()[1][order.numpy()]
    src=p[12:,:2]
    goal=p[:12,:2]
    joint=(src[:,None]==goal[None]).all(2)
    a=torch.tensor(joint,dtype=torch.float32)
    assert (a.sum(0)>=1).all()
    b=a/a.sum(0,keepdim=True)
    return b


class Predict(C.Predict):
    def __init__(self):
        super().__init__()
        self.register_buffer("pool",layout(self.order))
        self.alt=nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Linear(96,24))

    def alternatives(self,x):
        z=x.index_select(1,self.order)
        h=z[:,12:]
        ref=h.index_select(1,self.ref)
        a=h-h[:,:1]
        b=z[:,:12]-ref
        d,u,t,l=self.forecast(h)
        c=a@self.pool-a.index_select(1,self.ref)
        s=a-a.mean(1,True)
        g=a.mean(1,True)-a.index_select(1,self.ref)
        mean=c/u
        global_mean=g/u
        noise=A.rms(s)/u
        q=torch.cat([mean.abs().log1p(),global_mean.abs().log1p(),noise.log1p().expand(-1,12),
                     l.detach()],1)
        m,n=self.alt(q).clamp(-5.,2.).chunk(2,1)
        return b/u,d,t,l,mean,m,global_mean,n

    def scores(self,x):
        y,d,t,l,m,p,g,q=self.alternatives(x)
        def cost(y,r):return r+2.*torch.log1p((y*(-r).exp()).square()/3.)
        return y,d,cost(y-d,t),cost(y,l),cost(y-m,p),cost(y-g,q)

    def loss(self,x):
        _,_,a,b,c,d=self.scores(x)
        return (a+.45*b+.25*(c+d)).mean()

    def features(self,x):
        y,p,a,b,c,d=self.scores(x)
        # Use the normalized equal-weight mixture of three references.
        h=-torch.logsumexp(-torch.stack([b,c,d],2),2)+1.0986122886681098
        f=torch.cat([a,b,c,d,h-a,y.abs().log1p(),p.abs().log1p(),
                     y*p/(1.+y.square()+p.square())],1)
        return f,h-a


class Reader(C.Reader):
    def __init__(self,bank,key="Tested",width=288,rank=320,fixed=None):
        super().__init__(bank,key,width,rank,fixed)
        self.witness.forecaster=Predict()

    def acceptance(self,x):
        c,v,r=self.witness.odds(x)
        if self.kind=="Tested":return v.sigmoid()
        if self.kind=="Reduced":return (v+1.7).sigmoid()
        if self.kind=="Bare":return torch.ones_like(v)
        if self.kind=="Excess":return (r.sum(1,True)/2.).sigmoid()
        if self.kind=="Margin":return F.relu(2.*v.sigmoid()-1.)
        if self.kind=="Instant":return (v>0.).to(x)
        if self.kind=="Signal":return c.sigmoid()
        if self.kind=="Reserve":
            return torch.where(r.sum(1,True)>4.,(c+1.4).sigmoid(),v.sigmoid())
        raise KeyError(self.kind)
