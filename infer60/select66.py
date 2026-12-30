"""Local identification through order-constrained continuation of traveling profiles."""
import torch
from torch import nn
from torch.nn import functional as F
from reach53.frontier import centered
from reach53.gradient import Gradient,instruments
from reach53.operator import dense
from reach53.frames import objective_pair,risk
from reach53.origin import target
from reach53.continuation import WIDTHS
from .brackets66 import Order,Kernel,R,CHANNELS
from .select65 import magnitude as norm,distance

PRIMARY="Interleave"
TRAIN=(PRIMARY,"NoFront","NoBounds","NoEvidence","NoKernel","SlowOnly","NoCalibration","LocalOnly")
STATIC=5+len(WIDTHS)
CONTEXT=18
LOCAL=17


def cosine(a,b):
    return (a*b).mean(2)/(norm(a)*norm(b)).clamp_min(1.e-10)


class Interior(nn.Module):
    def __init__(self,name=PRIMARY):
        super().__init__()
        assert name in TRAIN
        self.name=name
        self.base=Gradient("Gradient")
        self.kernel=Kernel()
        self.order=Order()
        # Keep the frozen order constraints outside the gradient graph.
        self.pathscore=dense(LOCAL+CONTEXT,56,24)
        self.route=dense(24*2+CONTEXT,64,3)
        self.static=dense(24*2+CONTEXT,96,STATIC+2)
        self.quality=dense(24*2+CONTEXT,72,2)

    def path(self,p):
        dc,init,base,scale,unit,logits,u=self.base.path(p)
        plane,*stats=instruments(p,self.base.banks)
        unit=unit.clamp_min(1.e-20)
        code=p[:,75].long()
        v=centered(p[:,:75]-p[:,:1])/unit
        plain=centered(plane/unit)
        anchor=centered(base.detach()/unit)
        raw=centered(init.detach()/unit)
        mean,w,bank,err=self.kernel(v,code)
        mean,bank=centered(mean),centered(bank)
        az=self.order(v,code)
        sharp=az["center"]
        interp=az["linear"]
        curve=az["negative"]
        span=az["span"].clamp_min(1.e-6)
        profile=az["eps"]/span
        width=az["bound"]
        entry=az["gap"]
        speed=self.order.velocity.abs()[None].expand_as(width)
        pilot=v[:,:27].reshape(-1,3,9)
        a,b=pilot.diff(dim=1).unbind(1)
        nr=lambda v:norm(v).log1p()[:,None]
        context=torch.cat((torch.cat(stats,1).log1p(),nr(v),nr(plain),nr(raw),nr(anchor),
               nr(mean),nr(mean-plain),nr(mean-anchor),nr(centered(b)),nr(centered(a-b)),
               w.square().sum(1,True),err.amin(1,True).asinh(),w[:,-2:].sum(1,True),
               (code[:,None]//6)/2.,(code[:,None]%6)/5.),1)
        assert context.shape[1]==CONTEXT
        if self.name=="NoBounds":
            width=width*0.
            entry=entry*0.
        if self.name=="NoEvidence":
            profile=profile*0.
            curve=curve*0.
        temporal=(speed>.0).float()
        if self.name=="SlowOnly":
            # Replace only the propagation hypothesis with the smallest
            # available speed magnitude. Static estimates are unchanged.
            temporal=(speed<.19).float()
        if self.name in ("LocalOnly","NoFront"):temporal=temporal*0.
        cost=profile*20.+(curve/span).log1p()*2.
        rel=cost-cost.amin(1,True)
        sn=norm(sharp)
        il=norm(interp)
        features=torch.stack((cost.log1p(),rel.log1p(),profile,(curve/span).log1p(),width.log1p(),
             (width/span),entry.log1p(),speed.log1p(),sn.log1p(),il.log1p(),distance(sharp,interp).log1p(),
             cosine(sharp,interp),cosine(interp,anchor[:,None]),cosine(interp,plain[:,None]),
             cosine(interp,mean[:,None]),cosine(interp,raw[:,None]),(sn/(width+.001)).log1p()),2)
        assert features.shape[-1]==LOCAL
        if self.name=="NoKernel":
            mean=mean*0.
            bank=bank*0.
            context=context.clone()
            context[:,8:11]=0.
            context[:,13:16]=0.
            features=features.clone()
            features[:,:,14]=0.
        context=context.clamp(-18.,18.)
        h=self.pathscore(torch.cat((features.clamp(-18.,18.),context[:,None].expand(-1,R,-1)),2))
        h=h*temporal[:,:,None]
        summary=torch.cat([h.mean(1),h.amax(1),context],1)
        logit,interp_gate,adjust=self.route(torch.cat((h,summary[:,None,24:].expand(-1,R,-1)),2)).unbind(2)
        score=logit-rel
        score=score.masked_fill(temporal==0.,-1.e4)
        mixture=score.softmax(1)
        front=sharp+(interp-sharp)*interp_gate.sigmoid()[:,:,None]
        front=front*(1.+.8*adjust.tanh())[:,:,None]
        hidden=torch.bmm(mixture[:,None],front).squeeze(1)
        errmat=norm(hidden[:,None]-front)
        z=self.static(summary)
        branch=z[:,:STATIC+1]
        if self.name in ("NoFront","LocalOnly"):
            branch=torch.cat((branch[:,:-1],branch[:,-1:]*0.-1.e4),1)
        if self.name=="NoKernel":
            branch=torch.cat([branch[:,:4],branch[:,4:-1]*0.-1.e4,branch[:,-1:]],1)
        options=torch.cat((torch.stack((0.*anchor,anchor,raw,plain,mean),1),bank,hidden[:,None]),1)
        weights=branch.softmax(1)
        pred=torch.bmm(weights[:,None],options).squeeze(1)
        gain=.25+1.5*z[:,STATIC+1:STATIC+2].sigmoid()
        if self.name=="LocalOnly":gain=gain*0.+1.
        output=centered(pred*gain)
        quality=self.quality(summary)
        return dict(dc=dc,init=init,base=base,scale=scale,unit=unit,logits=logits,u=u,
            estimate=output,weights=weights,prob=mixture,quality=quality,span=span,
            velocity=speed,eps=profile,bound=width,scatter=errmat,front=hidden,support=entry,
            anchor=anchor,closer=mean,bank=bank,plane=plain,adjust=gain,raw=raw)

    def forward(self,p):
        z=self.path(p)
        return z["dc"]+z["estimate"]*z["unit"]

    def paired_loss(self,row):
        z=self.path(row[:,:77])
        unit,dc=z["unit"],z["dc"]
        y=row[:,77:]
        t,_=objective_pair(y,dc/unit,unit)
        def loss(f):
            _,guess=objective_pair(y,(dc+f)/unit,unit)
            return .8*risk(centered(t),centered(guess))+.2*risk(t,guess)
        with torch.no_grad():
            prob,angle=target(y,z["scale"],self.base.r)
        nll=-(prob*z["logits"].log_softmax(1)).sum(1)
        angular=((z["u"]-angle[:,None]).square().mean(2)*prob[:,1:]).sum(1)
        common=.45*loss(z["init"])+.55*loss(z["base"])+.045*nll+.15*angular
        # Derive only simulation supervision for the two trust signals. No
        # target packet is ever used to estimate a calibration parameter.
        prediction=z["estimate"]*unit
        with torch.no_grad():
            measure=centered(y)/unit
            n=norm(measure)
            actual=distance(z["estimate"],measure)
            total=(n+actual).clamp_min(1.e-7)
            rate=n/total
            hit=(actual<n).float()
        quality=z["quality"]
        covered=F.binary_cross_entropy_with_logits(quality[:,0],hit,reduction="none")
        value=F.binary_cross_entropy_with_logits(quality[:,1],rate,reduction="none")
        aux=.018*covered+.06*total.clamp(max=5.)*value
        final=loss(prediction)
        if self.name!="NoCalibration":final=final+aux
        # Supervise the transported response on a soft inlier mass only.
        if self.name not in ("NoFront","LocalOnly","NoEvidence"):
            strength=torch.exp(-16.*z["eps"].amin(1))
            final=final+.09*loss(z["front"]*unit)*strength
        return (.47*common+.53*final).mean()


def explain(z):
    w=z["weights"]
    q=z["prob"]
    v=z["velocity"]
    mean=lambda f:(q*f).sum(1)
    speed=mean(v)
    sd=mean((v-speed[:,None]).square()).sqrt()
    quality=z["quality"].sigmoid()
    e=z["estimate"]
    feature=torch.stack([quality[:,0],quality[:,1],1.-w[:,0],w[:,0],z["eps"].amin(1),
        w[:,-1],q.square().sum(1),1.-quality[:,1],speed,sd,mean(z["bound"]),w[:,4:-1].sum(1),
        norm(e),cosine(e[:,None],z["anchor"][:,None])[:,0],mean(z["eps"]),mean(z["support"]),
        w[:,3],norm(z["front"])],1)
    assert feature.shape==(len(q),len(CHANNELS))
    return feature


def operator(name):
    return Interior(name)
