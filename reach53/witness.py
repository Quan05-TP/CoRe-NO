"""Update an interior response with innovations observed on the exterior.

The predictor of the most recent exterior change has no access to this
time slice. A separate conditional readout propagates signed surprises.
For clean forecasts, simultaneous validation still uses observations no
later than the acquisition cutoff. No numerical parameters enter.
"""
import torch
from torch import nn
from .frames import Reader,bands
from .operator import dense
from .recovery import Step

INNOVATION=("Witness","NoWitness","NoInteraction","Magnitude","NaiveFlux","NoPrior","OneStage",
            "EqualVote","WideWitness","NoLate","NoShared","DetachWitness")
BASES=("DeepONet","DeepOdd")
NAMES=BASES+INNOVATION


class Deep(Reader):
    """A branch and coordinate trunk, common scales and sensor metadata."""
    def __init__(self,name):
        super().__init__()
        d=160
        self.kind=name
        self.branch=nn.Sequential(nn.Linear(304,512),nn.LayerNorm(512),nn.SiLU(),
                                  nn.Linear(512,512),nn.LayerNorm(512),nn.SiLU(),
                                  nn.Linear(512,512),nn.LayerNorm(512),nn.SiLU(),
                                  nn.Linear(512,d))
        self.trunk=dense(3,128,d)
        x=self.public.core.repeat(3,1)/2.
        t=torch.arange(3).float().repeat_interleave(16)[:,None]-1.
        self.register_buffer("queries",torch.cat([x,t],1),persistent=False)
        self.bias=nn.Parameter(torch.zeros(1))

    def estimate(self,packet,valid=None):
        p=self.public
        z,m,c,t,s=p(packet,valid)
        x,meta,_,_=p.orient(z,m,c,t)
        v=torch.cat([x,meta],2)
        if self.kind=="DeepOdd":
            a,b=self.branch(torch.cat([v,torch.cat([-x,meta],2)])).chunk(2)
            coeff=(a-b)*.5
            shift=self.bias*0.
        else:coeff=self.branch(v);shift=self.bias
        y=coeff@self.trunk(self.queries).T/(coeff.size(-1)**.5)+shift
        return p.undo(y.reshape(len(x),8,3,16)).mean(1),s,None


def past(p,packet,valid=None):
    # Identical public packet except the terminal values are removed
    # before centering, rates or amplitude information can depend on them.
    c=packet[:,75].long()
    frames=p.meta.index_select(0,c)[:,:1]
    n=torch.where(frames==3,25,15)
    ok=torch.arange(75,device=c.device)<75-n
    if valid is not None:ok=ok & valid
    return p(packet,ok)


class Witness(Reader):
    def __init__(self,name):
        super().__init__()
        assert name in INNOVATION
        self.kind=name
        d=256 if name=="WideWitness"else 192
        self.context=nn.Linear(513,d,bias=False)
        self.line=nn.Linear(54,d,bias=False)
        self.cue=nn.Sequential(nn.Linear(2*d+79,d),nn.LayerNorm(d),nn.SiLU())
        self.exchange=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.SiLU())
        self.step=Step(d)
        self.next=Step(d)
        self.guess=nn.Linear(d,25,bias=False)
        self.convert=nn.Linear(57,2*d,bias=False)
        self.change=nn.Sequential(nn.Linear(3*d+3,d),nn.LayerNorm(d),nn.SiLU())
        self.update=nn.Linear(d,2*d)
        self.readout=nn.Linear(d,48,bias=False)
        self.edge=nn.Linear(d,48,bias=False)
        self.head=nn.Linear(d,48)
        self.confidence=dense(d+27,144,27)
        if name=="Magnitude":self.amplitude=nn.Linear(d,3)

    def prior(self,packet,valid=None):
        p=self.public
        z,m,c,t,s=past(p,packet,valid)
        # The masked final row must not be a source of geometry validity.
        occ=m[:,-2:-1].expand_as(m)
        x,g,e,_=p.orient(z,occ,c,t)
        local=x.reshape(len(x),8,9,25)[:,:,:,:6].flatten(2)
        a=self.context(torch.cat((x,e),2))
        b=self.line(local)
        state=self.cue(torch.cat([a.square().log1p(),(a*b).asinh(),g],2))
        h=state.mean(1,True).expand_as(state)
        if self.kind=="NoShared":h=0.*h
        state=state+self.exchange(torch.cat([state,h],2))
        u,h=self.step(a,state,"RelayPlain")
        return self.guess(u),u,h,b,s

    def compute(self,packet,valid=None):
        k=self.kind
        p=self.public
        expected,u,h,side,before=self.prior(packet,valid)
        z,m,c,t,scale=p(packet,valid)
        x,g,edges,_=p.orient(z,m,c,t)
        delta=x[:,:,-25:]
        keep=g[:,:,50:75]
        # Convert normalized prior response into the common observation
        # units before forming an innovation. Preserve extreme arrivals.
        ratio=before/scale
        forecast=expected*ratio
        error=(delta-forecast)*keep
        aux=((1.e-4+error.square()).sqrt()*keep).sum()/keep.sum().clamp_min(1.)
        if k=="DetachWitness":
            forecast=forecast.detach()
            error=(delta-forecast)*keep
        if k=="NoLate":
            ratio=torch.ones_like(ratio)
            scale=before
            forecast=expected
        if k=="NoPrior":
            error=delta*keep
            forecast=forecast*0.
        # A common rescaling applies to all signed histories. The
        # weights and the comparison to the prior are even under sign.
        q=ratio if k=="Magnitude" else ratio.clamp(max=4.)
        u=u*q
        side=side*q
        if k=="NoLate":error=error*0.
        v=self.convert(torch.cat([error,edges[:,:,-32:]],2))
        a,b=v.chunk(2,2)
        if k=="NoLate":a,b=a*0.,b*0.
        feature=(a*u).asinh()
        if k=="NoInteraction":feature=0.*feature
        summary=torch.stack([forecast.square().mean(-1),error.square().mean(-1),
                             (forecast*error).mean(-1)],-1).asinh()
        state=self.change(torch.cat([h,a.square().log1p(),feature,summary],2))
        l,r=self.update(state).tanh().chunk(2,2)
        if k=="NaiveFlux":l,r=l*0.+1.,r*0.
        v=u+(1.+l)*a+r*b
        amp=None
        if k=="Magnitude":
            amp=1.+self.amplitude(state).mean(1).tanh()
            v=u+v*0.
            state=h+state*0.
        y,state2=self.next(v,h+state,"RelayPlain")
        if k=="OneStage":y=v+0.*y;state2=state+0.*state2
        local=side*(1.+state2.tanh())
        charts=p.undo((self.readout(y)+self.edge(local)).reshape(len(y),8,3,16))
        logits=p.undo(self.head(state2).view_as(charts))
        if k=="EqualVote":logits=logits*0.
        fitted=(charts*logits.softmax(1)).sum(1)
        if amp is not None:fitted=fitted*amp[:,:,None]
        with torch.no_grad():
            err=bands(charts-fitted[:,None],p.unit).mean(1)
            reverse=bands(charts-charts.roll(4,1),p.unit).mean(1)
            energy=bands(fitted,p.unit)
            signal=torch.cat([energy,err,reverse],2).log1p().flatten(1)
            context=torch.cat([state2.mean(1),signal],1)
        risk=self.confidence(context).reshape(len(y),3,3,3)
        if k in ("NoWitness","NoPrior"):aux=0.*aux
        return fitted,scale,risk,.08*aux

    def estimate(self,packet,valid=None):
        return self.compute(packet,valid)[:3]

    def fitted_components(self,packet,labels):
        y,s,r,a=self.compute(packet)
        return y,s,r,y,a


def build(name):
    if name in BASES:return Deep(name)
    return Witness(name)
