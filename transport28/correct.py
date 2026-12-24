"""An experimental one-step conditional response on a measured time slice.

Train an exterior forecast, a strip forecast and the gain taking a real
exterior forecast error to a signed interior correction. At fixed past
measurements the unbridged estimator is affine in the last measurement.
"""
import torch
from torch import nn
from . import affine as F
A,C,O,M,V=F.A,F.C,F.O,F.M,F.V


class Filter(F.Model):
    def __init__(self,name,mode,w,d,data):
        super().__init__(name,mode,w,d,data)
        j=self.synchronous.indices
        self.n=j.size(-1)
        self.register_buffer("recent",j[:,0].clone())
        self.register_buffer("previous",j[:,1].clone())
        idx=torch.arange(75)
        idx[j[0,0]]=j[0,1]
        self.register_buffer("past",idx)
        width=768
        self.motion=nn.Linear(384,self.n)
        self.reading=nn.Linear(self.n,width,bias=False)
        self.gate=nn.Linear(384,width)
        self.change=nn.Linear(width,160,bias=False)
        self.initial=nn.Linear(self.n,160,bias=False)
        if name=="Dense":
            self.direct=nn.Linear(384,self.n*160)
        if name=="Nonlinear":
            self.lift=nn.Linear(self.n,384,bias=False)
        if name in ("Thin","Half"):
            self.read=nn.Sequential(nn.Linear(424,320),*(C.Unit(320) for _ in range(3)),
                                    nn.LayerNorm(320),nn.Linear(320,384))

    def evidence(self,x):
        # Anything entering the first observer must be computed on
        # measurements through t=-1. Copy only the previous observation.
        masked=x.index_select(1,self.past)
        u,r=self.standard(masked)
        return u,r

    def filter(self,x):
        u,r=self.evidence(x)
        views,amp,h=self.extract(u)
        f=1.-2.*O.centered(u)[1][:,None]*self.flip
        g=(amp*r).clamp_min(1.e-6)
        take=lambda j:x.index_select(1,j.flatten()).view(-1,4,self.n)
        current=40.*(take(self.recent)-take(self.previous))/g[:,None]*f
        expected=self.motion(h)
        diff=current-expected
        if self.variant=="Direct":
            diff=current
        if self.variant=="Detach":
            diff=diff.detach()
        if self.variant=="Dense":
            delta=(self.direct(h).view(-1,4,160,self.n)*diff[:,:,None]).sum(-1)*.16
        elif self.variant=="Nonlinear":
            delta=self.out(h+self.lift(diff))-self.out(h)
        elif self.variant=="Constant":
            delta=self.initial(diff)
        else:
            z=self.reading(diff)
            delta=self.change(z*self.gate(h))+.33*self.initial(diff)
        dv=torch.gather(delta,2,self.restore[None].expand(len(x),-1,-1))*g[:,None]*f
        mean=views*r[:,None]
        posterior=mean+dv
        a=self.edges(h[:,0])
        log,scale=self.spectral(h[:,0])
        t=self.bridge(x)
        units,rate=self.standard(x)
        local=.55*self.synchronous(units).mean(1).repeat(1,4)*rate
        m=posterior.mean(1)
        p=t*m+(1.-t)*local
        roi=lambda v:v.detach().index_select(-1,self.core)
        spread=(roi(posterior)-roi(m)[:,None]).square().mean(1)
        power=((scale.square()*log.detach().exp())@self.spatial)*g.square()
        logits=self.probe(torch.cat([h.mean(1).detach(),roi(p),roi(p).abs(),spread,roi(m),
                                       roi(local),roi(power.log1p())],1))
        q=torch.cat([logits,m,posterior.flatten(1),a,log,g],1)
        return p,q,expected-current,mean.mean(1),t,local

    def forward(self,x):
        p,q,e,m,_,_=self.filter(x)
        if self.training:
            q=torch.cat([q,e.flatten(1),m],1)
        return p,q

    def variants(self,x):
        p,q,e,m,t,l=self.filter(x)
        return {"base":m,"prior":t*m+(1.-t)*l,"local":l}


def objective(p,y,q,net):
    q,e,m=q.split((1354,4*net.n,160),1)
    loss=A.objective(p,y,q,net)
    if net.variant=="Free":
        return loss
    u=e.square().mean()
    v=(m-y).square().mean()
    return loss+.12*u+.15*v


def build(mode,kind,data=None):
    name=kind.split(".")[-1]
    if data is None:
        w,d=torch.zeros(84,84),torch.zeros(2,3,84,84)
    else:
        w,d=O.design(data,mode),M.moments(data,mode)
    return Filter(name,mode,w,d,data),objective
