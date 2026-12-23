"""Predict the joint second moment of transported responses directly.

A rank-M real factor of the space-time second moment also carries the
conditional first moment. Laminar and reflected paths stay distinct.
The covariance is positive semidefinite by construction, for every
receiver subset, phase projection and multiscale observable.
"""
import numpy as np
import torch
from torch import nn
from ..h17 import propagation as P
from ..h18.causal import band_map
from ..h15.source import rms
from . import gauge,stream as S

def features(f,transform):
    # f: [batch, factor, 5, 100]. All features are linear in the field.
    x=f[:,:,1:].reshape(*f.shape[:2],4,10,10)
    near=x[:,:,:,3:7,:]
    lateral=x.transpose(-1,-2)[:,:,:,3:7,:]
    front=torch.stack((near[...,:5],near.flip(-1)[...,:5],lateral[...,:5],
                       lateral.flip(-1)[...,:5]),2)
    # receiver = (side,tangential position,depth). One quadrature at 1/4.
    a,b,c,d=front.unbind(3)
    phase=torch.stack([a-c,d-b],-1)*.5
    # 10 retained spatial frequencies, three time offsets.
    space=(f[:,:,-3:]@transform).flatten(-2)
    return phase,space

def gram(f,transform):
    p,w=features(f,transform)
    a,b=p.unbind(-1)
    # Spatial phase coherence within each observed face. Pool over
    # tangential sites only after computing the product at that site.
    # Orientation is held fixed. Cross-depth offsets 1 to 4 are tested.
    v=torch.stack((a,b),-1).permute(0,2,1,3,5,4)
    x=v.flatten(2,3).flatten(-2)
    power=x.transpose(-2,-1)@x
    # [batch,4,10,10], real and imaginary components along the last axes
    re=power[:,:,:5,:5]+power[:,:,5:,5:]
    im=power[:,:,5:,:5]-power[:,:,:5,5:]
    phase=torch.stack((re,im),-1).flatten(1)/4.
    # Full cross-scale / cross-time matrix.
    cov=(w.transpose(1,2)@w).flatten(1)
    return phase,cov

def geometry():
    q,_=band_map(10)
    k=np.arange(100)
    sel=(k//10+k%10)<=3
    u=torch.tensor(q[:,sel],dtype=torch.float32)
    grid=torch.arange(100).view(10,10)
    center=grid[3:7,3:7].flatten()+400
    return u,center

def distances(pred,truth,eps):
    # Scale is measurable from the exterior only and remains fixed during
    # the second moment fit. Direct squared loss targets the conditional
    # expectation of a bounded joint statistic of the hidden trajectory.
    return ((pred-truth).square().mean(1)/(eps**2))

def normalize(f,amp):
    u=f/amp[:,None,:,None]
    # The target is the second moment of a *radially saturated* response.
    # All factors on a prediction share one denominator.
    scale=u.square().sum(1).mean((1,2)).view(-1,1,1,1)
    return u/(.16+scale).sqrt()

class Moment(gauge.Joint):
    def __init__(self,kind,g=12,h=144,k=16):
        method,front,tail=kind.split("-")
        super().__init__(front+"-"+tail,g,h,k)
        self.method=method
        self.orig=kind
        self.rank=3
        w,u=geometry()
        order=torch.cat([P.mapping(8),P.mapping(4)])
        for key,v in (("order",order),("times",torch.tensor([-3.5,-1.5,-.5,.5,1.5])),
                      ("depths",torch.arange(1,11).float()),("basis",w),("center",u)):
            self.register_buffer(key,v)
        if tail=="direct":
            self.map=nn.Linear(h,500)
            self.map.weight.data.mul_(.1)
            self.map.bias.data.zero_()
        self.extra=nn.Linear(h,2*h)
        self.extra.weight.data.mul_(.4)
        self.extra.bias.data.zero_()
        if method not in ("First","Full","Phase","Scale","Point","Diagonal","Shuffle","Stop"):
            raise ValueError(method)

    def predict(self,x,m,rank=None):
        h,p,amp=self.encode(x,m)
        rank=self.rank if rank is None else rank
        if rank==3:
            extra=self.extra(h).view(len(x),self.g,2,-1).transpose(1,2)
            h=torch.cat((h[:,None],extra),1).flatten(0,1)
        elif rank!=1:raise ValueError(rank)
        if self.tail=="direct":f=self.map(h)
        else:f=self.map.field_at(h,self.times,self.depths)
        v=f.gather(2,self.order.expand(len(h),-1,-1))*self.sign[None,:,None]
        left=v[:,:8].mean(1).view(len(x),rank,500)
        right=v[:,8:].mean(1).view_as(left)
        return (left+p[:,None]*(right-left))*amp[:,None],amp

    def forward(self,x,mask):
        f,_=self.predict(x,mask,1)
        return f[:,0,self.center]

def risk(model,w,q,n,truth):
    y=w[:,S.N:]
    x=w[:,:S.N]
    # Dense labels are the aligned trailing half of the batch only.
    a=model(x[:-n],q[:-n])
    f,amp=model.predict(x[-n:],q[-n:])
    b=f[:,0,model.center]
    core=torch.cat((a,b))
    z=torch.where(q,x,0.)
    xc=(z-z.sum(1,keepdim=True)/S.BUDGET)*q
    sd=(xc.square().sum(1,keepdim=True)/S.BUDGET).clamp_min(1.e-16).sqrt()
    obj=lambda p,t,s:(rms(p-t)/(.25*s+rms(t))).mean()
    base=obj(core,y,sd)
    field=f.view(n,3,5,100)
    mu=field[:,0]
    target=truth.view(n,5,100)
    dense=obj(mu,target,sd[-n:,None])
    diff=obj(mu[:,2:]-mu[:,1:-1],target[:,2:]-target[:,1:-1],sd[-n:,None])
    base=base+.24*dense+.06*diff
    # Conditional second moments in observed units, stabilized identically.
    v=field
    if model.method=="Point":v=torch.cat((v[:,:1],v[:,1:]*0.),1)
    if model.method=="Stop":v=torch.cat((v[:,:1].detach(),v[:,1:]),1)
    w1,w2=gram(normalize(v,amp),model.basis)
    t1,t2=gram(normalize(target[:,None],amp),model.basis)
    if model.method=="Shuffle":t1,t2=t1.roll(1,0),t2.roll(1,0)
    if model.method=="Diagonal":
        def diag(x):return x.view(len(x),30,30).diagonal(dim1=1,dim2=2)
        w1,t1=w1*0.,t1*0.
        w2,t2=diag(w2),diag(t2)
    p=distances(w1,t1,1.).mean()
    s=distances(w2,t2,6.).mean()
    active=model.method
    return base+.025*((0. if active in ("First","Scale")else p)
                      +(0. if active in ("First","Phase")else s))
