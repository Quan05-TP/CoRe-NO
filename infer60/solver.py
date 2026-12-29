"""Signed continuation by learning conditional directional loss derivatives."""
import torch
from torch import nn
from torch.nn import functional as F
from reach53.gradient import Gradient,instruments
from reach53.frontier import centered
from reach53.operator import dense
from reach53.origin import target,rms
from reach53.frames import objective_pair,risk
from .pencil import Pencil,power

# Every branch gets its own full paired optimization. No test-time ensemble.
PRIMARY="Resolve"
ARMS=(PRIMARY,"NoGenerator","FixedSlope","NoEnergy","PointMass","NoRay",
      "NoSupport","NoAnchor","OnlyFirst","LowNoise","HighNoise","PureEvidence")
RAYS=(0.,.045,.13,.32,.65,1.,1.55,2.45,4.,7.,12.)
A=17
G=10
D=5
K=len(RAYS)


def cosine(u,v):
    return ((u*v).mean(-1,True)/(rms(u)*rms(v))).clamp(-1.,1.)


def risk_path(y,ray,length,t):
    """Dimensionless subgradient of the spatial norm along a ray.

    Use the right derivative at an exact collision including the flat atom.
    Both arguments use the same public scale, detached from the ray optimizer.
    """
    direction=ray/rms(ray)
    r=t[None,:,None]*length[:,None]*direction[:,None]-y[:,None]
    n=power(r).sqrt()
    return torch.where(n<1.e-12,torch.ones_like(n),
                       (r*direction[:,None]).mean(-1,True)/n.clamp_min(1.e-12)).squeeze(2)


def stationary(z,t):
    # Minimize the integral of a monotone piecewise-linear subgradient.
    # Take the leftmost minimizer when the curve has a zero segment.
    left,right=z[:,:-1],z[:,1:]
    width=(right-left).clamp_min(1.e-9)
    return ((-left/width).clamp(0.,1.)*t.diff()[None]).sum(1,True)


def monotone(l):
    # Any nondecreasing sequence in [-1,1] is a scaled cumulative mass.
    return 2.*l.softmax(1)[:,:-1].cumsum(1)-1.


class Resolve(nn.Module):
    def __init__(self,name=PRIMARY):
        super().__init__()
        assert name in ARMS
        self.name=name
        self.base=Gradient("Gradient")
        mode={"NoGenerator":"static","OnlyFirst":"axis","LowNoise":"smooth",
              "HighNoise":"rough"}.get(name,"main")
        self.pencil=Pencil(mode)
        self.register_buffer("t",torch.tensor(RAYS),persistent=False)
        self.embed=dense(A+G+D,64,48)
        self.rank=dense(2*48+G,64,3)
        self.merge=dense(2*48+G,96,5)
        self.confidence=dense(2*48+G+6,128,K+1+3)
        self.use_ray=name!="NoRay"

    def path(self,p):
        dc,init,anchor,scale,unit,logits,u=self.base.path(p)
        plane,*metrics=instruments(p,self.base.banks)
        if self.name=="NoAnchor":
            anchor,plane=anchor*0.,plane*0.
        # All lengths are observable. Any dependence on the absolute amplitude
        # of the source is an unwanted cue, so cancel the common unit.
        unit=unit.clamp_min(1.e-19)
        a=anchor/unit
        b=plane/unit
        proposals,attrs,std,slope,ell=self.pencil(p,fit_slope=self.name!="FixedSlope")
        w=centered(proposals)/unit[:,None]
        std=std/unit[:,None]
        if self.name=="NoEnergy":
            attrs=torch.cat([attrs[:,:,:7],attrs[:,:,7:13]*0.,attrs[:,:,13:]],2)
            ell=ell*0.
        if self.name=="PointMass":
            attrs=torch.cat([attrs[:,:,:14],attrs[:,:,14:16]*0.,attrs[:,:,16:]],2)
            std=std*0.
        m=torch.cat(metrics,1).log1p()
        pa=p[:,:27].reshape(len(p),3,9)
        v=pa.diff(dim=1)
        accel=rms(v[:,1]-v[:,0])/unit
        g=torch.cat([m,(rms(a)+1.e-5).log(),(rms(b)+1.e-5).log(),
                     (scale/unit).log(),accel.log1p(),(p[:,75:76]//6)/2.,
                     p[:,76:77].log()*.25],1).clamp(-12.,12.)
        global_input=g[:,None].expand(-1,len(self.pencil.specs),-1)
        local=torch.cat([attrs,global_input,cosine(w,a[:,None]),cosine(w,b[:,None]),
                         (rms(w)+1.e-6).log(),(std+1.e-6).log(),
                         (rms(w)/(std+.0001)).log1p()],2)
        z=self.embed(local.clamp(-16.,16.))
        summary=torch.cat([z.mean(1),z.amax(1),g],1)
        raw=self.rank(torch.cat([z,summary[:,None,48:].expand(-1,z.size(1),-1)],2))
        # Infer a distribution over local generator, orientation and length.
        # The additive soft evidence is defeasible under model misspecification.
        weights=(raw[:,:,0:1]+2.*ell).softmax(1)
        amp=1.+raw[:,:,1:2].tanh()
        if self.name=="PureEvidence":
            weights=(12.*ell).softmax(1)
            amp=torch.ones_like(amp)
        pred=(weights*amp*w).sum(1)
        alt=(raw[:,:,2:3].softmax(1)*w).sum(1)
        if self.name=="PureEvidence":alt=pred
        mixing=self.merge(summary)
        spread=(weights*(power(w-pred[:,None])+std.square())).sum(1).clamp_min(1.e-16).sqrt()
        parts=torch.stack((pred,alt,a,b,torch.zeros_like(b)),1)
        mix=mixing.softmax(1)
        if self.name=="NoSupport":
            mix=torch.cat([mix[:,:4]/mix[:,:4].sum(1,True).clamp_min(1.e-7),
                           mix[:,4:]*0.],1)
        proposal=(parts*mix[:,:,None]).sum(1)
        # Opposite proposals can cancel across continuation routes.
        # The confidence head is fitted on the current detached ray. The
        # proposal itself has its own supervised loss, including when rejected.
        rawlen=rms(proposal.detach())
        ref=torch.maximum(rawlen,(scale.detach()/unit)*.012)
        covariates=torch.cat([summary.detach(),(rawlen+.00001).log(),
            (spread.detach()+.00001).log(),cosine(proposal.detach(),a.detach()),
            cosine(pred.detach(),a.detach()),cosine(pred.detach(),alt.detach()),
            (weights.detach().square().sum(1)+1.e-6).log()],1)
        aux=self.confidence(covariates.clamp(-18.,18.))
        grad=monotone(aux[:,:K+1])
        magn=stationary(grad,self.t)
        axis=proposal/rms(proposal).detach()
        estimate=axis*ref*magn
        if not self.use_ray:estimate=proposal
        if self.name=="NoSupport":estimate=axis*ref*magn.clamp_min(.15)
        return dict(dc=dc,init=init,anchor=anchor,scale=scale,unit=unit,logits=logits,u=u,
                    proposal=proposal,ref=ref,estimate=estimate,derivative=grad,aux=aux[:,K+1:],
                    mix=mix,spread=spread,weights=weights.squeeze(2),slope=slope.squeeze(2),
                    evidence=ell.squeeze(2),candidate=pred)

    def estimate(self,p):
        q=self.path(p)
        return q["dc"]/q["unit"]+q["estimate"],q["unit"]

    def forward(self,p):
        q=self.path(p)
        return q["dc"]+q["unit"]*q["estimate"]

    def paired_loss(self,row):
        q=self.path(row[:,:77])
        y=row[:,77:]
        unit,dc=q["unit"],q["dc"]
        label,_=objective_pair(y,q["proposal"],unit)
        def cost(spatial):
            _,out=objective_pair(y,dc/unit+spatial,unit)
            return .8*risk(centered(label),centered(out))+.2*risk(label,out)
        with torch.no_grad():
            prob,angle=target(y,q["scale"],self.base.r)
            change=centered(y)/unit
            truth=risk_path(change,q["proposal"].detach(),q["ref"],self.t)
            # Three separate diagnostics. Is flat locally improvable on this
            # ray? Is the returned vector better than flat? How much is saved?
            pred=q["estimate"].detach()
            mag=power(change).sqrt()
            err=power(change-pred).sqrt()
            useful=(err<mag).float()
            improvable=(truth[:,:1]<0.).float()
            saved=(mag-err)/(mag+err+1.e-5)
        nll=-(prob*q["logits"].log_softmax(-1)).sum(1)
        angular=((q["u"]-angle[:,None]).square().mean(2)*prob[:,1:]).sum(1)
        anchor=.45*cost(q["init"]/unit)+.55*cost(q["anchor"]/unit)+.045*nll+.15*angular
        derivative=(q["derivative"]-truth).square().mean(1)
        aux=q["aux"]
        classification=F.binary_cross_entropy_with_logits(
            aux[:,:2],torch.cat([improvable,useful],1),reduction="none").mean(1)
        magnitude=(aux[:,2:].tanh()-saved).square().flatten()
        # Avoid self-fulfilling rejection. Gradients of the root itself do
        # not train the direction or derivative head.
        score=.40*anchor+.48*cost(q["proposal"])+.12*cost(q["candidate"])
        return (score+.115*derivative+.014*classification+.035*magnitude).mean()


def make(name):
    return Resolve(name)
