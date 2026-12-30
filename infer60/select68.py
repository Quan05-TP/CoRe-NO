"""Conditional score fields for the signed spatial norm, anchored at H53.

The geometric median is a vector root of a score equation. Estimate all
components, including the part orthogonal to the anchor. The reciprocal
residual marks directions whose derivative changes rapidly near the root.
"""
import torch
from torch import nn
from torch.nn import functional as F
from reach53.frontier import centered
from reach53.origin import Origin,target
from reach53.operator import dense,Update
from reach53.frames import objective_pair,risk,dct

PRIMARY="ScoreField"
TRAIN=(PRIMARY,"RadialScore","NoCurvature","NoScoreLoss","NoVectorStep",
       "NoResponseMode","FreeScore","UnitCurvature")
CHANNELS=("chance","ratio","slope","gain","size","scale","novel","curve",
          "resolution","alignment","anchor","orthogonal","low","high","solution","ceiling")


def dot(x,y):
    return (x*y).mean(-1,True)


def norm(z,eps=1.e-12):
    return (dot(z,z)+eps*eps).sqrt()


def response(a,y,width):
    delta=y-a
    inv=(dot(delta,delta)+width.square()).rsqrt()
    return delta*inv,inv


def tangent(g,a):
    return a*(dot(a,g)/dot(a,a).clamp_min(1.e-10))


class Field(nn.Module):
    def __init__(self,variant=PRIMARY,d=160):
        super().__init__()
        assert variant in TRAIN
        self.variant=variant
        self.h53=Origin("MeanShell")
        self.register_buffer("toglobal",self.h53.revert.argsort(-1),persistent=False)
        self.link=nn.Linear(450,d,bias=False)
        self.ext=nn.Linear(75,d,bias=False)
        self.init=nn.Linear(16,d,bias=False)
        self.ctx=dense(3*d+230+8,d,d)
        self.step=Update(d)
        self.score=nn.Linear(d,16,bias=False)
        self.attend=dense(d,72,16)
        self.cost=dense(d,96,6)
        self.register_buffer("dct",torch.tensor(dct()[:,1:3]),persistent=False)

    def path(self,p):
        dc,first,x,scale,unit,logits,u=self.h53.path(p)
        unit=unit.clamp_min(1.e-20)
        f,g,delta,rough,_=self.h53.charts(p)
        a=centered(x.detach()/unit)
        anchor=a
        if self.variant=="NoResponseMode":anchor=a*0.
        v=anchor[:,None].expand(-1,8,-1).gather(-1,self.toglobal[None].expand(len(p),-1,-1))
        s,t,k=self.link(f),self.ext(delta),self.init(v)
        extra=logits.detach().softmax(-1)[:,None].expand(-1,8,-1)
        h=self.ctx(torch.cat([s.square().log1p(),(s*t).asinh(),(t*k).asinh(),g,extra],2))
        odd,h=self.step(s+t+k,h,"NoProduct")
        vec=self.h53.back(self.score(odd))
        w=self.h53.back(self.attend(h)).softmax(1)
        direction=centered((vec*w).sum(1))
        # An odd bounded conditional spatial score, in RMS units.
        grad=direction*(1.+dot(direction,direction)).rsqrt()
        proj=tangent(grad,a)
        if self.variant=="RadialScore":grad=proj
        z=self.cost(h.mean(1))
        width=.004+.008*norm(a)
        # width * E[1/r] is bounded and lies in (0,1].
        precision=z[:,:1].sigmoid().clamp_min(.0001)
        curv=(width/precision).clamp(max=2.)
        if self.variant=="NoCurvature":curv=.04+.6*norm(a)
        if self.variant=="UnitCurvature":curv=torch.ones_like(curv)*.2
        low=(grad@self.dct)@self.dct.T
        mult=2.*z[:,1:3].sigmoid()
        if self.variant=="RadialScore":mult=mult.mean(1,True).expand(-1,2)
        move=curv*(mult[:,:1]*low+mult[:,1:2]*(grad-low))
        if self.variant=="NoVectorStep":move=move*0.
        free=.65+.7*z[:,3:4].sigmoid() if self.variant=="FreeScore" else 1.
        value=centered(free*a+move)
        return dict(dc=dc,unit=unit,scale=scale,logits=logits,u=u,first=first,x=x,
            a=a,estimate=value,width=width,grad=grad,raw=z,curv=curv,mult=mult,step=move)

    def forward(self,p):
        z=self.path(p)
        return z["dc"]+z["estimate"]*z["unit"]

    def paired_loss(self,row):
        z=self.path(row[:,:77])
        y=row[:,77:]
        scale,dc=z["unit"],z["dc"]
        t,_=objective_pair(y,dc/scale,scale)
        def loss(f):
            _,guess=objective_pair(y,(dc+f)/scale,scale)
            return .8*risk(centered(t),centered(guess))+.2*risk(t,guess)
        with torch.no_grad():
            prob,angle=target(y,z["scale"],self.h53.r)
            truth=centered(y)/scale
            score,inv=response(z["a"],truth,z["width"])
            n=norm(truth)
            err=norm(truth-z["estimate"])
            frac=n/(n+err).clamp_min(1.e-10)
            wins=(err<n).float()
        angular=((z["u"]-angle[:,None]).square().mean(2)*prob[:,1:]).sum(1)
        nll=-(prob*z["logits"].log_softmax(1)).sum(1)
        # The anchor is trained on its original objective. No end-to-end
        # gradient from the vector head reaches its spatial estimate.
        base=.45*loss(z["first"])+.55*loss(z["x"])+.045*nll+.15*angular
        aux=(z["grad"]-score).square().mean(1)
        weights=torch.cat((z["width"]*inv,wins,frac),1)
        # Keep the target columns in the same order without constructing
        # an index tensor on the host during a CUDA graph capture.
        out=torch.cat((z["raw"][:,:1],z["raw"][:,4:6]),-1)
        quality=F.binary_cross_entropy_with_logits(out,weights.clamp(0.,1.),reduction="none")
        h=(aux+.6*quality[:,0])*(0. if self.variant=="NoScoreLoss" else .06)
        yc,guess=objective_pair(y,z["estimate"],scale)
        second=risk(centered(yc),centered(guess))
        return (base+.62*second+h+.01*quality[:,1:].sum(1)).mean()


def explain(z):
    a=z["a"]
    grad=z["grad"]
    mv=z["step"]
    out=z["estimate"]
    return torch.cat([z["raw"][:,4:].sigmoid(),norm(grad),norm(mv),norm(out),
           z["scale"]/z["unit"],norm(grad-tangent(grad,a)),z["curv"],z["width"],
           dot(out,a)/(norm(out)*norm(a)).clamp_min(1.e-10),norm(a),norm(mv-tangent(mv,a)),
           z["mult"],norm(grad-z["step"]),z["raw"][:,:1].sigmoid()],1)


def operator(name):
    return Field(name)
