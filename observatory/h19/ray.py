"""Estimate bidirectional scale transport with observable characteristic functions.

Fit time translation of a conditional trace likelihood and response
through the SAME paired states. Geometry is explicit. One operator
connects any observed difference with any other and with any target.
The residual relative to this fitted propagation can excite a separate
response. An ablation discards every nonlinear correction.
"""
import numpy as np
import math,torch
from torch import nn
from . import arrival,modes
from ..h15 import operator,reader
from ..h15.source import rms
from ..h17 import propagation as P


def points(plan,g):
    i,j=modes.adjacent(plan)
    # The same set of physical measurements, re-indexed per orientation.
    xy=np.einsum("gij,bj->gbi",modes.transforms(g),plan[:,:2]-9.5)
    t=plan[:,2]
    dt=(t[i]-t[j]).astype("f4")
    mid=.5*(t[i]+t[j])
    # Normalize the difference by its temporal length. The weights
    # below multiply the *inverse* scale on prediction and observation.
    T=(np.eye(len(plan))[i]-np.eye(len(plan))[j])/dt[:,None]
    ids=np.concatenate((np.broadcast_to(mid[None,:,None],(g,len(i),1)),
                        xy[:,i]+[5.,5.5],np.broadcast_to(dt[None,:,None],(g,len(i),1))),2)
    return torch.from_numpy(ids).float(),torch.from_numpy(T.T).float()


def maps(plan,g,k):
    a,b=points(plan,g)
    pts=P.locations()
    q,f=P.harmonics(k)
    recv=torch.cat((pts,torch.ones(len(pts),1)),1)
    # Obs and target coordinates differ only in exposure length.
    source=a
    return dict(obs=source,meter=b,aim=recv,template=q,spectrum=f)


def real_table(p,dct,law,rotation):
    # p[...,4] time midpoint, transverse coordinate, depth, duration.
    # Two phase-conjugate velocities, two transverse channels, k carriers.
    t,u,d,l=p.unbind(-1)
    b=(u[...,None,None]*dct*math.pi/10.).cos()
    c,s=rotation.cos(),rotation.sin()
    a,r=b.unbind(-1)
    b=torch.stack((c*a+s*r,c*r-s*a),-1)
    phase=d[...,None,None]*law[:,:2]
    rate=t[...,None,None]*law[:,2:]
    arg=torch.stack((rate-phase,rate+phase),-1)
    factor=torch.sinc(l[...,None]*law[:,2]*(.5/math.pi))
    gain=b*factor[...,None]
    table=torch.stack([arg.cos(),-arg.sin()],-1)*gain[...,None,None]
    return table.flatten(-4)/math.sqrt(len(law))


class Ray(arrival.Arrival):
    def __init__(self,name,kind,data,h=192,k=32):
        super().__init__(name,"Fixed",data,h,k)
        self.variant=kind
        self.constant_rate=True
        operator.register(self,maps(reader.geometry(name),self.g,self.k))
        self.theta=nn.Parameter(torch.linspace(-.4,.4,k))
        self.traces=nn.Linear(h,8*k)
        self.update=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,4*k))
        self.traces.weight.data.mul_(.065)
        self.traces.bias.data.zero_()
        self.update[-1].weight.data.mul_(.1)
        self.update[-1].bias.data.zero_()
        self.relax=nn.Parameter(torch.tensor(.45))
        del self.speed,self.wave

    def table(self):
        q=self.spectrum+.33*self.step.tanh()
        a=q[:,:2]
        if self.variant=="Flat"or self.action=="flat":a=0.*a
        if self.action=="reverse":a=-a
        w=q[:,2:]
        if self.variant=="Frozen"or self.action=="frozen":w=0.*w
        law=torch.cat((a,w),1)
        c=self.theta
        if self.variant=="Separate"or self.action=="separate":c=c*0.
        return real_table(self.obs,self.template,law,c),real_table(self.aim,self.template,law,c)

    def encode(self,z):
        h,gain=super().encode(z)
        return (h,z),gain

    def inference(self,state,scale):
        h,z=state
        n,g,_=h.shape
        signed=scale*self.sign[None,:,None]
        R,B=self.table()
        v=self.traces(h)
        # Learned diagonal *positive* metric controls which joint
        # phase responses can explain measured residuals. Two real
        # quadratures of each incident/reflected complex path are tied.
        weight=.06+.94*self.update(h).sigmoid()
        if self.variant=="Uniform"or self.action=="uniform":weight=0.*weight+.53
        if self.variant=="Linear"or self.action=="linear":v=v*0.
        if self.action=="flip":v=v.view(n,g,self.k,2,2,2).flip(-2).flatten(2)
        # Use a frame-independent upper bound on the Lipschitz constant
        # of G diag(weight) G^T. The sample-dependent mapping can only
        # become more contractive when amplitudes are shrunk.
        L=R.square().sum((-1,-2)).mean().clamp_min(.00001)
        alpha=(.08+1.8*self.relax.sigmoid())/L
        observation=(z@self.meter)/scale[:,0].clamp_min(.00001)
        def predict(a):
            return (((a.transpose(0,1)@R.mT).transpose(0,1))*self.sign[None,:,None]).mean(1)
        def apply(a,r):
            d=((r[None]@R).transpose(0,1)*self.sign[None,:,None])
            return a+alpha*(d.unflatten(-1,(4*self.k,2))*weight[...,None]).flatten(-2)
        before=observation-predict(v)
        if self.variant=="Off"or self.action=="off":alpha=0.*alpha
        if self.variant=="Wrong"or self.action=="wrong":observation=observation.roll(3,1)
        # Same polarizations, global correction measured at *all* stations.
        for _ in range(3):v=apply(v,observation-predict(v))
        after=observation-predict(v)
        return v,signed,B,before,after

    def decode(self,state,scale,count=0,stats=False):
        v,signed,b,pre,post=self.inference(state,scale)
        n,g,_=v.shape
        central=v@b[self.central].T
        pred=central.gather(2,self.output.expand(n,-1,-1))*signed
        aux=None
        if count:
            field=v[-count:]@b.T
            aux=(field.gather(2,self.order.expand(count,-1,-1))*signed[-count:]).mean(1)
        if stats:return aux,pre,post
        return pred.mean(1),pred,aux

    def learning(self,z,y,count):
        f,pre,post=self.decode(*self.encode(z),len(z),True)
        fit=(rms(post)/(.27+rms(pre.detach()))).mean()
        if self.variant in ("NoTrace","Off"):fit=fit*0.
        return f,.12*fit
