"""H272. Conditional directional derivatives and causal input controls.

H269 results motivated these rules. Any H240 score from these weights is
a retrospective diagnostic. All fitting and validation still use H246 only.
"""
import torch,numpy as np
from torch.nn import functional as F
from . import model262 as n,features261 as f
from .model262 import frames,normalize,convert,dimensions,ticks,BATCH

METHODS=("Repeat","Local","Moment","DropHistory","Randomize","Signed","Censored","Path","PathLocal","SoftPath")
GATE=("Signed","Censored","Path","PathLocal","SoftPath")
GRID=(0.,.0125,.025,.05,.10,.20,.30,.40,.50,.6,.7,.8,.90,1.,1.20)


class Net(n.Net):
    def __init__(self,key,*dims):
        super().__init__(*dims)
        self.key=key
        self.register_buffer("grid",torch.tensor(GRID))
    def forward(self,x,g,r,m):
        key=self.key
        if key in ("Local","PathLocal"):g=g*0.
        if key=="DropHistory":r=r*0.
        if key=="Moment":g=torch.cat([g[:,:-45],g[:,-45:]*0.],1)
        if key=="Randomize"and self.training:
            # Record-wise dropout, with no compensating scale at inference.
            g=g*(torch.rand((len(g),1),device=g.device)>.5)
        out=super().forward(x,g,r,m)
        return out


def components(key,out,z,m):
    a,b,c,d,e,f0=n.terms(out)
    w=n.weights(c+a,m)
    proposal=(w*z).sum(1)
    size=proposal.norm(dim=-1)
    # Obtain a conditional derivative curve along this one fitted ray.
    # Projection onto the monotone cone uses a prefix maximum at test
    # and in the action. The unprojected head gets the auxiliary loss.
    raw=(w.detach().mean(2,True)*b).sum(1).tanh()
    score=raw.cummax(1).values
    grid=out.new_tensor(GRID)
    # Trapezoid quadrature of the change in expected Euclidean loss.
    risk=F.pad((((score[:,1:]+score[:,:-1])*.5)*grid.diff()).cumsum(1),(1,0))
    if key=="Signed":
        gain=(1.+12.*score[:,0]).neg().sigmoid()
    elif key=="Censored":
        gain=torch.where(score[:,0]<-.055,1.,0.)
    elif key=="SoftPath":
        gain=((-(risk+.01*grid)*60.).softmax(1)*grid).sum(1)
    else:
        gain=grid[risk.argmin(1)]
    pred=proposal*gain[:,None]
    radius=((n.weights(c,m).squeeze(2)*d.squeeze(2)).sum(1)).clamp(-7.,4.).exp()
    return pred,radius,w,proposal,raw,score,risk,gain


def objective(key,out,z,m,freq,y,band):
    if key not in GATE:return n.objective("Modes",out,z,m,freq,y,band)
    pred,rad,w,value,raw,score,risk,gain=components(key,out,z,m)
    a,b,c,d,e,v=n.terms(out)
    delta=(value-y).norm(dim=1).clamp_min(1.e-6)
    direct=(delta/(.35+.65*band)+.10*(delta+.02).log()).mean()
    hh=value.detach()
    unit=hh/hh.norm(dim=1,keepdim=True).clamp_min(1.e-8)
    diff=hh[:,None]*y.new_tensor(GRID)[None,:,None]-y[:,None]
    # Exact one-sided directional derivative if a residual vanishes.
    desired=(diff*unit[:,None]).sum(-1)/diff.norm(dim=-1).clamp_min(1.e-9)
    desired=torch.where(diff.norm(dim=-1)<1.e-9,torch.ones_like(desired),desired).clamp(-1.,1.)
    curve=(raw-desired).square().mean()
    monotone=F.relu(-raw.diff(dim=1)).mean()
    init=(raw[:,0]-desired[:,0]).square().mean()
    loss=((pred-y).norm(dim=1).clamp_min(.00001).log().detach()-rad.log()).abs().mean()
    ordering=(z-y[:,None]).norm(dim=-1).add(.01).log()
    prior=n.weights(-2.3*ordering[...,None],m)
    kl=-(prior*c.masked_fill(~m[...,None],-1.e4).log_softmax(1)).sum(1).mean()
    return direct+.025*kl+.40*curve+.14*init+.03*monotone+.03*loss+.0005*out.square().mean()


@torch.no_grad()
def infer(net,src,key,mode="base",n=128):
    from . import model262 as base
    if key not in GATE:return base.infer(net,src,"Modes",n=n)
    results=[]
    for j in range(0,len(src[0]),n):
        x,g,r,m,z,coef=[t[j:j+n]for t in src[:6]]
        out=net(x,g,r,m)
        a,b,p,unit,raw,score,risk,gain=components(key,out,z,m)
        results.append((unit if mode=="free"else a,b,p))
    return tuple(torch.cat(v)for v in zip(*results))
