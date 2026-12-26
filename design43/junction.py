"""Jointly fit a policy and the endpoint response on its selected paths.

Each simulated case has all options. A small uniform subset trains a
conditional *difference of risks* on common draws. The remainder is
allocated to the current decisions with explicit exploration. Held
cases use only one path and the same 75 requested scalar readings.
"""
import torch
from torch import nn
import torch.nn.functional as F
from . import choice as X, designs as D, aperture as A


class Signals(X.Policy):
    def __init__(self,encoder,d=112):
        super().__init__(encoder.signed,encoder.even,d)
        # Learn pairs of phase contrasts in the observed history. Expose
        # sign products of the innovation and either local clock trend.
        self.lead=nn.Linear(d,72)
        self.align=nn.Linear(encoder.signed,24,bias=False)
        self.update=nn.Sequential(nn.Linear(72+2*24+17,96),nn.SiLU(),nn.Linear(96,1))
        from .prolong import extrapolate
        self.register_buffer("lag",extrapolate()[:,D.table()[0,:4]].flatten())

    def next(self,h,x,a,v,encoded):
        raw=x.index_select(1,self.lag)
        z,y,w=raw.chunk(3,1)
        u=z-y
        t=u-(y-w)
        trust=A.rms(u).square()/(A.rms(u).square()+A.rms(t).square())
        base=torch.where(a[:,None].bool(),x[:,4:8],z+trust*(u+.6*trust*t))
        err=v-base
        w=err/(A.rms(err)+.02*encoded[2])
        g=self.align(encoded[0]).unflatten(-1,(6,4))
        # Correlate the four actual residuals with predicted phase cues.
        cov=g*w[:,None]
        norm=(v-x.mean(1,keepdim=True))/encoded[4][:,8:9]
        val=(err.abs()/encoded[2]).log1p()
        f=torch.cat([cov.flatten(1),g.square().flatten(1),w.abs(),w*norm,
                     val,norm.abs(),a[:,None].float()],1)
        return .05*self.update(torch.cat([self.lead(h),f],1))


def adjust(p,y,u):
    # Downweight very small observed rates less aggressively than
    # the inverse magnitude of the current target. Do not learn the
    # empirical mean of ratios to the hidden change.
    r=((p-y).square().mean(-1,keepdim=True)+(.005*u).square()).sqrt()
    d=u+.075*A.rms(y)
    return r/d


class Model(X.Choice):
    def __init__(self,bank,key="Junction",paired=16,learn=.72,**kwargs):
        super().__init__(bank,key,paired=paired,**kwargs)
        self.learn=learn
        self.policy=Signals(self.sensor.enc)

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
        pred,views,r=self.estimate(q,allv[ix,j],j)
        target=x[:,355:].index_select(0,ix)
        unit=signals[2]
        objective=D.end_error if self.kind=="Balanced"or getattr(self,"balanced",False)else adjust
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
        return base+.026*cal+2.4*value


def create(key,bank):
    if key=="Balanced":return Model(bank,key)
    if key=="Implicit":return Model(bank,key,learn=0.)
    if key=="Coupled":return Model(bank,key,paired=4)
    if key=="Junction":return Model(bank,key)
    if key in ("Times","Normals","Combined","Space"):
        return Model(bank,key,fixed=("Times","Normals","Combined","Space").index(key))
    if key in ("Paths","NoDirection","NoClosure","NoContinuation","PathsTime","PathsWide"):
        from .paths import Decoder
        return Decoder(bank,key,width=384 if key=="PathsWide"else 288,
                       fixed=0 if key=="PathsTime"else None)
    if key in ("Coupling","NoJet","Backward","NoLong","NoNear","NoPhaseJet","Focused",
               "OnTime","OnEdge","OnMix","OnSpace"):
        from .continuum import Reader
        return Reader(bank,key,fixed=dict(OnTime=0,OnEdge=1,OnMix=2,OnSpace=3).get(key))
    raise KeyError(key)
