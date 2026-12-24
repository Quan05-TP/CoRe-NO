"""Observable time dilation and continuation at unmeasured spatial sites.

The lagged signal determines an internal reporting scale, never supplied
by metadata. The local rate and the finite-horizon response are physically
anchored by the central difference and the integral remainder, respectively.
"""
import numpy as np
import torch
from torch import nn
from continuum25 import strong as A, response as D
from . import harmonic as V

C,O,I,T=V.C,V.O,V.I,V.T
NAMES=("Joint","Direct","Open","Common","Slow","Raw","Thin","Deep","Old",
       "Flat","Level","Static","Pure","Smooth","Repeat","Full","Offset",
       "Simple","Fast","Strong","Marginal","NoBound","Gain","Ratio","Hard",
       "Mean","Broad","Sharp","Width","Gated","Velocity","Free","Frozen")


def locations(mode):
    q=I.sites()[I.arrays()[mode]]
    idx={tuple(p):i for i,p in enumerate(q)}
    labels=sorted(set(-q[:,2]))
    assert labels[0:2]==[0,1]
    lag=int(labels[2])
    triple=np.array([(i,idx[x,y,-1],idx[x,y,-lag]) for i,(x,y,t) in enumerate(q)
                     if t==0 and (x,y,-lag) in idx])
    assert triple.shape==(16,3)
    single=np.array([i for i,(x,y,t) in enumerate(q) if t==0])
    latest=np.asarray([idx[x,y,0] for x,y,t in q])
    pos,inv=O.grid(mode)
    # x[m] with m corresponding to the most recent observation at the same site.
    # Obtain true differences BEFORE gathering into a view with missing entries.
    previous=np.arange(len(q))
    delta=np.ones(len(q))
    for i,(x,y,t) in enumerate(q):
        newer=np.flatnonzero((q[:,:2]==[x,y]).all(1)&(q[:,2]>t))
        if len(newer):
            j=newer[q[newer,2].argmin()]
            previous[i]=j
            delta[i]=q[j,2]-t
    return triple.T.copy(),lag,single,latest,previous,delta


def root(x):
    return (x.square().mean(-1,keepdim=True)+1.e-18).sqrt()


def observe(x,net):
    i,j,k=net.points.unbind(0)
    a,b,c=[x.index_select(1,d)for d in (i,j,k)]
    u=a-b
    v=(b-c)/(net.lag-1.)
    current=x.index_select(1,net.latest)
    levels=x.index_select(1,net.single)
    rate=x.index_select(1,net.previous)-x
    fresh=levels-levels.mean(1,keepdim=True)
    # The measurement is a dimensionless second divided difference.
    # In a smooth, excited limit both alpha and beta are O(step).
    r=u.square().mean(-1,keepdim=True).sqrt()
    scale=root(fresh)
    alpha=2.*root(u-v)/(root(u)+root(v))/net.lag
    beta=r/(scale+.0001)
    return r,scale,alpha,beta,rate,current


def fitted(x,net):
    # Saturating clock. Correct for different irregular stride geometries.
    kind=net.name
    r,sd,a,b,z,cur=observe(x,net)
    rate=.40 if net.lag==4 else .48
    if kind in ("Ratio","Full"):
        speed=b*3.
    elif kind=="Gain":
        speed=a/rate
    else:
        speed=(a*b/(.30*rate)).clamp_min(1.e-14).sqrt()
    if kind=="Slow":
        speed=speed*.71
    if kind in ("Fast","Free"):
        speed=speed*1.62
    h=speed.clamp(max=1.)*(r>0.).to(r.dtype)
    if kind in ("Open","Raw","Old"):
        h=h*0.+1.
    d=(x-cur)/h.clamp_min(1.e-5)
    x0=cur+d
    if kind in ("Direct","Old","Level"):
        x0=x
    return x0,z,r,h,sd,a,b


def tangent(y):
    # Symmetric, fourth-order derivative from finite-volume increments
    # at [-2,-1], [-1,0], [0,1], [1,2]. No case observes these values.
    a,b,c,d=y.reshape(-1,4,40).unbind(1)
    return (7.*(b+c)-(a+d))/12.


def integrate(v,dt):
    # Cubic fit to four time-interval averages.
    # Solve in the integral basis to evaluate at a new effective horizon.
    a,b,c,d=v.unbind(-2)
    u=(7.*(b+c)-(a+d))/12.
    w=(a+d-b-c)/4.
    t=(d-a-3.*(c-b))/12.
    q=(c-b)-t
    f=dt[...,None]
    x=(u+f.square()*w/3.)
    z=f*(q*.5+f.square()*t*.5)
    # Integral moments for the cubic at the outer pair are +/-15/4.
    return torch.stack((u+f.square()*w*7./3.-f*(q*1.5+f.square()*t*7.5),
                        x-z,x+z,u+f.square()*w*7./3.+f*(q*1.5+f.square()*t*7.5)),-2)


class Core(A.Mirror):
    def __init__(self,name,mode,w):
        super().__init__("Symmetric",mode,w)
        self.name=name
        self.mode=mode
        tri,self.lag,latest,site,prev,dt=locations(mode)
        for k,h in (("points",tri),("latest",site),("single",latest),("previous",prev)):
            self.register_buffer(k,torch.tensor(h,dtype=torch.long))
        self.register_buffer("step",torch.tensor(dt,dtype=torch.float32))
        self.register_buffer("chart",V.windows())
        self.direct=name in ("Old","Direct","Raw","Common","Simple")
        if not self.direct:
            self.read[0]=nn.Linear(344,384)
        self.probe=nn.Sequential(nn.Linear(384+64,224),nn.SiLU(),nn.Linear(224,9))
        if name in ("Gated","Joint","Velocity","Free","Strong","Sharp","Broad","Pure","Fast"):
            self.route=nn.Sequential(nn.Linear(384,640),nn.SiLU(),nn.Linear(640,768))
            self.motion=nn.Linear(84,384,bias=False)
            self.project=nn.Linear(384,160,bias=False)
        else:
            self.route=None

    def views(self,x):
        kind=self.name
        adapted,z,r,h,sd,alpha,beta=fitted(x,self)
        feat,f,amp=self.coordinates(adapted)
        v=O.project(z/self.step.sqrt(),self.map)*f
        vh=v/r.clamp_min(1.e-6)[:,None]
        vh=vh.clamp(-7.,7.)
        if not self.direct:
            extras=torch.cat([r,sd,alpha.clamp(max=2.),beta.clamp(max=2.)],1)
            if kind=="Thin":
                extras=extras*0.
            feat=torch.cat([feat,vh,extras[:,None].expand(-1,4,-1)],-1)
        context=self.read(feat)
        q=self.out(context)
        base=q*amp[:,None]
        if self.route is not None:
            a,b=self.route(context).chunk(2,-1)
            change=self.project(self.motion(vh)*(a+.2)*b.sigmoid())*amp[:,None]
            if self.name=="Pure":
                base=base*0.
        else:
            change=base*0.
        def restore(v):
            return torch.gather(v,2,self.restore[None].expand(len(v),-1,-1))*f
        raw=restore(base+change)
        # The endpoint tends to a local tangent as the clock tends to zero.
        # At a native step the cubic transform is exactly identity.
        warped=integrate(raw.view(len(x),4,4,40),h).reshape_as(raw)
        if kind in ("Flat","Simple","Raw","Old","Open","Direct"):
            warped=raw
        if kind=="Static":
            warped=tangent(raw.reshape(-1,160)).reshape(len(x),4,1,40).expand(-1,-1,4,-1).reshape_as(raw)
        speed=h
        if kind in ("Old","Raw","Open","NoBound"):
            speed=speed*0.+1.
        out=warped*speed[:,None]
        return out,context,restore(base)*speed[:,None],h

    def result(self,x):
        v,rep,m,h=self.views(x)
        p=v.mean(1)
        t=p.detach().index_select(1,self.core)
        s=v.detach().index_select(2,self.core)
        spread=(s-t[:,None]).square().mean(1)
        rate=tangent(p.detach()).reshape(-1,4,10)[:,:,3:7].flatten(1)
        q=self.probe(torch.cat([rep.detach().mean(1),t,t.abs(),spread,rate],1))
        return p,q,m.mean(1),v

    def forward(self,x):
        p,q,m,v=self.result(x)
        return p,torch.cat([q,m,v.flatten(1)],1)

    def variants(self,x):
        p,q,m,v=self.result(x)
        return {"base":m,"half":.5*(m+p),"double":2*p-m}


def loss(p,y,q,net):
    s,m,v=q.split((9,160,640),1)
    name=net.name
    c=net.core
    a,b=D.contrast(p),D.contrast(y)
    err=(a.detach()-b).index_select(2,c)
    ok=(err.square().mean(2)<b.index_select(2,c).square().mean(2)).float()
    check=nn.functional.binary_cross_entropy_with_logits(
        s[:,6:].reshape(-1,4,3),ok[:,None].expand(-1,4,-1))
    score=C.objective(p,y,s[:,:6],net,pair=False)+.044*check
    value=D.ratio(a,b,c,name,1)
    weight=.21
    if name in ("Strong","Hard","Broad","Width"):
        weight=.36
    if name in ("Smooth","Marginal","Repeat"):
        weight=.095
    if name=="Mean":
        weight=0.
    if name=="Width":
        weight=.58
    if name=="Sharp":
        weight=.6
    if name in ("Broad","Deep"):
        value=value[:,:1]*.67+.33*value
    aux=(v.reshape(-1,4,160)-y[:,None]).square().mean(-1)
    anchor=(tangent(p)-tangent(y)).square().mean(1)
    rate=.28 if name not in ("Raw","Thin","Pure") else 0.
    return score+weight*value.mean()+.13*(aux+.005).sqrt().mean()+rate*(anchor+.01).sqrt().mean()


def build(mode,kind,data):
    name=kind.split(".")[-1]
    if name not in NAMES:
        raise ValueError(kind)
    w=O.design(data,mode) if data is not None else torch.zeros(84,84)
    return Core(name,mode,w),loss
