"""Learn marginal benefit at successive lengths along a proposed response.

Every simulation supplies the realized change of loss for *every*
scale on the same ray, with no new simulation or alternate sensor
purchase. Convexity makes these differences nonincreasing. A
second, sign-symmetric target hypothesis has a nonpositive gain for
all actions. Its conservative lower bound is minus the step length.
"""
import torch
from torch import nn
import torch.nn.functional as F
from design43 import designs as D,continuum as U,choice as X,aperture as A
from . import witness as W


def benefit(p,y,nodes):
    # Positive is better. Exact zero mass is left in the target law.
    # Gain per step divided by the displacement is bounded by 1.
    size=torch.linalg.vector_norm(p,dim=-1,keepdim=True)
    dif=p[:,None]*nodes[None,:,None]-y[:,None]
    r=torch.linalg.vector_norm(dif,dim=-1)
    return (-r.diff(dim=1)/(size*nodes.diff()[None]).clamp_min(1.e-26)).clamp(-1.,1.)


def pool(v):
    # Least squares projection onto a decreasing sequence. Since
    # adjacent lengths are equal we can use the min-max formula.
    b=v.shape[1]
    sums=F.pad(v.cumsum(1),(1,0))
    ind=torch.arange(b,device=v.device)
    length=(ind[None]-ind[:,None]+1).clamp_min(1)
    means=(sums[:,None,1:]-sums[:,:-1,None])/length
    mask=ind[None]>=ind[:,None]
    means=means.masked_fill(~mask[None],-2.)
    high=means.flip(2).cummax(2).values.flip(2)
    return high.cummin(1).values.diagonal(dim1=1,dim2=2)


class Reader(U.Reader):
    def __init__(self,bank,key="Benefit",width=288,rank=320,fixed=None):
        super().__init__(bank,"NoLong",width,rank,fixed)
        self.kind=key
        self.learn=.84
        self.witness=W.Witness()
        self.register_buffer("levels",torch.arange(13)/8.)
        self.gain=nn.Sequential(nn.Linear(width+16,192),nn.SiLU(),nn.Linear(192,96),
                                nn.SiLU(),nn.Linear(96,12))
        self.risk=nn.Sequential(nn.Linear(width+16,128),nn.SiLU(),nn.Linear(128,2))

    def read(self,x,raw,j):
        data,extra=self.sensor.complete(x,raw,j)
        p,v,h=self.channel(data,extra,D.frames(j))
        unit=A.rms(x-x.mean(1,keepdim=True))
        norm=A.rms(x[:,:8]-x[:,8:16])+.015*unit
        center=p.reshape(-1,4,4)
        m=center.mean((1,2))[:,None]
        a=center.mean(2)
        b=center.mean(1)
        d=center-a[:,:,None]-b[:,None]+m[:,None]
        q=torch.cat([A.rms(f)for f in (p,m,a-m,b-m,d.flatten(1),raw-x.mean(1,True),
                      extra[:,0],(v-p[:,None]).flatten(1))],1)
        stat=torch.cat([(q/norm+.001).log(),(q/unit+.001).log()],1)
        feat=torch.cat([h,stat],1).detach()
        return p,v,self.risk(feat),self.gain(feat)

    def action(self,p,raw,score):
        # The nominal action chooses the longest prefix with
        # positive increments. In the robust arm replace the
        # unobserved conditional loss under the null by its bound.
        g=pool(raw.clamp(-1.,1.))
        prob=score.sigmoid()
        if self.kind=="NoNull":prob=prob*0.+1.
        if self.kind=="WeakNull":prob=(score+1.4).sigmoid()
        if self.kind=="SoftNull":g=g*prob
        else:g=prob*g-(1.-prob)
        if self.kind=="Smooth":
            z=(g/.032).sigmoid().sum(1,True)/8.
        else:z=(g>0.).to(p).sum(1,True)/8.
        if self.kind=="SoftNull":z=z*prob
        if self.kind=="Reject":z=(g[:,:1]>0.).to(p)
        return z

    def estimate(self,x,raw,j):
        p,v,r,g=self.read(x,raw,j)
        logit=self.witness(x)
        z=self.action(p,g,logit)
        out=p*z
        prob=logit.sigmoid()*r[:,:1].sigmoid()
        prob=torch.where(z>0.,prob,torch.zeros_like(prob))
        return out,v*z[:,None],torch.cat([torch.logit(prob.clamp(.00001,.99999)),r[:,1:]],1)

    def loss(self,x,picks):
        n=len(x)
        m=n//self.paired
        cond=x[:,:67]
        u=self.sensor.enc(cond)
        h,f=self.policy(u)
        allv=self.sensor.reports(x)
        legs=torch.arange(n,device=x.device)
        a=(f[:,0].detach()>0.).long()
        first=torch.cat([self.sensor.arms.expand(m,4).flatten()//2,a[m:]])
        ix=torch.cat([legs[:m,None].expand(-1,4).flatten(),legs[m:]])
        q=cond.index_select(0,ix)
        v=allv[ix,2*first,:4]
        signals=tuple(b.index_select(0,ix)if b is not None else None for b in u)
        second=self.policy.next(h.index_select(0,ix),q,first,v,signals).flatten()
        best=2*first[4*m:]+second.detach()[4*m:].lt(0.).long()
        toss=torch.rand(n-m,device=x.device)
        explore=torch.randint(0,4,(n-m,),device=x.device)
        rest=torch.where(toss<self.learn,best,explore)
        j=torch.cat([self.sensor.arms.expand(m,4).flatten(),rest])
        if self.key_fixed():j=j*0+self.fixed
        pred,views,r,gain=self.read(q,allv[ix,j],j)
        target=x[:,355:].index_select(0,ix)
        unit=signals[2]
        objective=D.end_error
        err=objective(pred,target,unit)
        aux=objective(views,target[:,None],unit[:,None]).mean(1)
        assert err.shape==aux.shape==(len(ix),1)
        def avg(t):
            return (.25*t[:4*m].sum()+t[4*m:].sum())/n
        base=avg(err+.054*aux)
        # What is recoverable? Heads see only the response network
        # state, and are trained on actual improvement over zero.
        quality=X.accuracy(D.end_error(pred.detach(),target,unit),pred.detach(),target,unit)
        cal=avg(F.binary_cross_entropy_with_logits(r[:,:1],quality[:,:1],reduction="none")+
                F.smooth_l1_loss(r[:,1:],quality[:,1:],beta=.10,reduction="none"))
        g=second[:4*m].reshape(m,2,2)[:,:,0]
        actual=err[:4*m].detach().reshape(m,4)
        paths=actual.view(m,2,2)
        chosen=paths.gather(2,(g.detach()<0.).long()[...,None]).squeeze(2)
        d=chosen[:,0]-chosen[:,1]
        # Square loss on differences estimates conditional mean,
        # not conditional median. Clip extreme tail influence only.
        def risk(p,y):
            return (p-y.clamp(-.75,.75)).square().mean()
        value=(risk(f[:m,0],d)+risk(f[:m,1:],actual-actual.mean(1,keepdim=True))
               +risk(g,paths[...,1]-paths[...,0]))
        if self.key_fixed():value=0.*value
        # The gain head sees the predictor output, never the
        # target at inference. No feedback to the proposed ray.
        goals=benefit(pred.detach(),target,self.levels)
        loss=avg((gain-goals).square().mean(1,True))
        return base+.026*cal+2.4*value+.14*loss+.03*self.witness.loss(cond,self.kind)
