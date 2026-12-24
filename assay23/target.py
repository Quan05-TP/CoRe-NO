"""Train for mean physical RMSE and ask what the observations can support.

Let s(x) be the scale divided out on input and let D_j be the training
mean of target RMS on simulation population j. The exact sample gradient
of the physical relative RMSE is s(x)/D_j times that of normalized RMSE.
No sample's unseen target sets its own example weight. The deployment
predictor still never observes s directly or learns the population ID.
"""
import numpy as np
import torch
from torch import nn
from observatory.h15 import operator
from observatory.h15.source import rms,norm
from observatory.h22 import supply as S,bank,relay as K
from . import origin as O
from . import evidence as E
from . import dual as D
from . import transport as T

RULES=("Physical","Faithful","Sqrt","Weights","Plain","Unanchored","Uniform",
       "Ignorant","ReverseEvidence","Echo","Gate","Trained","Irrelevant","NoOverlap",
       "PhysicalDual","SqrtDual","Measured","NoPhase","NoFlow")


def exact(a):
    # The norm at zero has a legal zero subgradient. A positive loss
    # floor makes tiny but resolvable changes permanently ambiguous.
    return torch.linalg.vector_norm(a,dim=-1,keepdim=True)/(a.shape[-1]**.5)


def ratios(samples):
    # D_j includes all rows and is constant within a population.
    out=[]
    for x,y in samples:
        _,s=norm(x.double())
        g=exact(y.double()).mean()
        if not torch.isfinite(g)or g<=0:raise ValueError("invalid group denominator")
        out.append(s/g)
    return out


def train_rows(data):
    # fit.bundle divides all appended tags by the same input standard
    # deviation. Preserve the physical factor by pre-multiplication.
    records=S.rows(data)
    w=ratios(data["fit"])
    ans=[]
    for (x,y),v in zip(records,w):
        s=norm(x)[1]
        ans.append((x,torch.cat((y,v.to(y)*s),1)))
    return ans


def profile(y,clock,aperture,nest,ring):
    # Quadrature coefficients and successive spatial means in the same units.
    q=y.view(len(y),5,100)
    a=O.time_coordinates(q)[:,aperture]
    outer=a[:,:,:1]
    angles=O.product(clock[:,:,None,:],a)
    p=torch.cat((angles[:,:,-1:],angles[:,:,1:]-angles[:,:,:-1]),2)
    m=q@nest
    g=m[:,:,1:]-q@ring[:,:4]
    scale=torch.cat([m[:,:,[0,3]],g],2)
    return p.flatten(1),scale.flatten(1)


def reliability(x,t,base=.036):
    # Approximate held-in skill is used for shaping training ONLY.
    # Dual sample splits estimate squared-error improvement of
    # externally anchored directions in the observable linear span.
    groups=torch.arange(len(x),device=x.device)//4%2
    good=torch.zeros_like(t)
    eye=torch.eye(x.shape[1],device=x.device,dtype=x.dtype)
    for i in (0,1):
        v=x[groups!=i]
        w=t[groups!=i]
        reg=base*len(v)
        good[groups==i]=x[groups==i]@torch.linalg.solve(v.T@v+reg*eye,v.T@w)
    return 1.-(t-good).square().sum()/(t.square().sum().clamp_min(1.e-14))


@torch.no_grad()
def estimate(model,data):
    stats=[]
    for i in range(6,16):
        a=data["fit"][i][0][:6144]
        z,s=norm(a.double())
        y=data["aux"][i][:len(z)].double()/s
        ref=O.exterior(z.float(),model).double()
        p,q=profile(y,ref,model.rays,model.levels.double(),model.rings.double())
        x=torch.cat((z,(z@model.motion.double()).reshape(len(z),4,75)[:,2],
                     z.square().clamp_max(8.)-.5,z[:,:1]*0.+1.),1)
        # Use the fit fold only. The scale used to choose reliable
        # coordinate groups can be learned from the exterior.
        speed=rms(z[:,:8]-z[:,8:16])
        scale=(speed+.012)
        row=torch.stack([reliability(x,v/scale)for v in (p,q)])
        stats.append(row)
    stats=torch.stack(stats,0)
    u=(stats-.035)*14.
    return dict(quality=stats.float(),weight=u.sigmoid().float())


class Receiver(O.Reader):
    def __init__(self,mode,data,kind="Measured",h=112,k=24,depth=3):
        if kind not in RULES:raise ValueError(kind)
        super().__init__(mode,data,"Parent",h,k,depth)
        self.variant=kind
        operator.register(self,estimate(self,data))

    def anchor(self,z):
        p=E.beliefs(z,self)[0]
        w=p[:,6:]@self.weight
        if self.variant=="ReverseEvidence":w=p[:,6:]@(1.-self.weight)
        if self.variant=="Irrelevant":w=p[:,6:]@self.weight.roll(3,0)
        if self.variant=="Uniform":w=w*0.+.5
        if self.variant=="Ignorant":w=w*0.+1.
        return w

    def estimate(self,z):
        # Preserve the unmodified readout of the parent in the primary
        # loss comparison. The two learned gain arms use learned units.
        x,info,rate=self.coordinates(z)
        p,a,b=self.routing(info)
        h=O.sector.lifted(x,2.*a)
        for layer in self.layers:h=torch.cat((layer(h[:,:8]),layer(h[:,8:])),1)
        coarse=self.out(O.balance.lift(h,b))
        f=T.deorient(coarse,self.order,self.sign,p)*rate
        mass=E.beliefs(z,self)[0]
        tags=torch.cat((info,mass),1)
        state=f.view(len(z),5,100)
        mean=state.mean(-1)
        logits=self.gains(tags)
        scale=(logits.view(len(z),5,2).tanh()*.48).exp()
        if self.variant in ("Gate","Trained"):
            f=((mean*scale[:,:,0])[:,:,None]+(state-mean[:,:,None])*scale[:,:,1,None]).flatten(1)
        target=f[:,self.central]
        context=torch.cat((tags,h.mean(1),h.square().mean(1).clamp_min(1.e-8).sqrt(),p,rate,
             target.mean(1,keepdim=True)/rate,rms(target)/rate,scale[:,-1]),1)
        return f,self.cert(context.detach())


def create(tag,mode,d,b,h=112,k=24,depth=3):
    dual=tag in ("PhysicalDual","SqrtDual")
    m=D.Dual(mode,d,"DualFrame",h,k,depth) if dual else Receiver(mode,d,tag,h,k,depth)
    return m,lambda m,z,y:loss(m,z,y,b*10//16,tag)


def loss(m,z,y,n,tag):
    w=y[:,-1:]
    # Scale the objective to keep gradient magnitudes near the parent.
    a=(.22*torch.sqrt((rms(z[:,:8]-z[:,8:16])+.000004).clamp(.00003,.9))
         +.10*rms(z[:,:8]-z[:,8:16]))
    u=(a+rms(y[:,:16])).reciprocal()
    if tag in ("PhysicalDual","SqrtDual"):
        f,logits=m.certify(z)
    else:f,logits=m.estimate(z)
    v=f[:,m.central]
    target=y[:,:16]
    full=w
    if tag=="Plain":full=u
    elif tag in ("Sqrt","SqrtDual","Gate","Trained"):full=(w*u).sqrt()
    elif tag=="Weights":full=.25*w+.75*u
    elif tag=="NoOverlap":full=1./(.035+a)
    stage=exact(v-target)
    cost=(stage*full).mean()
    g=f[-n:].view(n,5,100)
    h=y[-n:,16:516].view_as(g)
    q=exact(g-h)
    diff=exact((g[:,2:]-g[:,1:-1])-(h[:,2:]-h[:,1:-1]))
    s=a[-n:,None]
    old=(q/(s+rms(h))).mean()+.25*(diff/(s+rms(h[:,2:]-h[:,1:-1]))).mean()
    if tag=="Faithful":old=(w[-n:,None]*q).mean()+.25*(w[-n:,None]*diff).mean()
    if tag=="Unanchored":old=old*0.
    cost=cost+.29*old
    if tag in ("PhysicalDual","SqrtDual"):
        b=D.value(v.detach(),target,z)
        return cost+.047*((logits[:,:4]-b[:,:4]).square().mean()+
                 nn.functional.binary_cross_entropy_with_logits(logits[:,4:],b[:,4:]))
    aux=O.other(f.detach().view(len(z),5,100)[:,-2,m.central-400],v.detach(),target)
    cost=cost+.028*((logits[:,:6]-aux).square().mean()+
        nn.functional.binary_cross_entropy_with_logits(logits[:,6:],(aux>0.).float()))
    if tag in ("Physical","Faithful","Plain","Sqrt","Weights","NoOverlap","Unanchored","Trained"):
        return cost
    ref=O.exterior(z[-n:],m)
    p,scale=profile(g,ref,m.rays,m.levels,m.rings)
    t,mean=profile(h,ref,m.rays,m.levels,m.rings)
    v=m.anchor(z[-n:])
    phase=exact(p-t)/(s[:,0]+exact(t))
    flux=exact(scale-mean)/(s[:,0]+exact(mean))
    if tag=="NoFlow":flux=flux*0.
    if tag=="NoPhase":phase=phase*0.
    if tag=="Echo":v=v[:,[1,0]]
    return cost+.29*(v[:,:1]*phase+v[:,1:]*flux).mean()
