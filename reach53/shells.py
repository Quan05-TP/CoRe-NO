"""Bounded-scale spatial continuation using signed exterior moments.

Compare evidence from levels, local differences and apparent motion on
the *actual* measured geometry. No knowledge of pitch or physical labels.
"""
import numpy as np
import torch
from torch import nn
from .aperture import design, GAPS,CORE
from .aperture_reader import Chord,scale
from .operator import dense
from .frontier import centered

MOMENTS=("Shell","NoMemory","NoLocal","NoPlane","NoTransport","OnlyJets","NoSpeed","NoResidual")


def features(x):
    a,b=x.T
    return np.stack((np.ones(len(x)),a,b,a*b,a*a-b*b,a*a+b*b),1)


def instruments():
    """Linear maps in sample coordinates. Reproduce affine increments exactly."""
    result=[]
    for g in GAPS:
        for plan in design(g):
            scale0=g+1.5
            points=(plan[:,:2]+.5)/scale0
            time=plan[:,2]
            mask=np.ones(75)
            mask[[8,17,26]]=0. # landmark geometry is not shared by all charts
            stations=np.flatnonzero((time==0)&(mask==1))
            coords=points[stations]
            V=features(coords)
            P=np.linalg.pinv(V,rcond=1.e-7)
            A=np.eye(75)[stations]
            last=[np.flatnonzero(np.all(points==p,1)&(time==-1))[0]for p in coords]
            diff=A-np.eye(75)[last]
            mean=A-.5*diff
            pilot=features(coords[:8])[:,:3]
            old=(np.eye(75)[9:17]-np.eye(75)[:8])
            accel=diff[:8]-old
            # Project the current change under a first-order spatial model.
            core=(np.asarray(CORE)+.5)/scale0
            T=features(core)
            first=T[:,:3]@np.linalg.pinv(V[:,:3])@diff
            second=T@P@diff
            tangent=T[:,:3]@np.linalg.pinv(pilot)@accel
            W=points.copy()
            W[mask==0]=0
            linear=np.column_stack((np.ones(75),W))
            q=np.eye(75)-linear@np.linalg.pinv(V[:,:3])@mean
            q=q*mask[:,None]
            harmonic=np.eye(75)-np.column_stack([np.ones(75),W])@np.linalg.pinv(pilot)@diff[:8]
            assert np.allclose(first@np.column_stack((time,time[:,None]*points)),
                               T[:,:3])
            assert np.allclose(second@np.column_stack((time,time[:,None]*points)),
                               T[:,:3])
            # Residual of the latest measured increments against a pilot plane.
            residual=harmonic-np.eye(75)
            for j,k in zip(stations,last):residual[j]+=np.eye(75)[j]-np.eye(75)[k]
            residual[time!=0]=0
            residual*=mask[:,None]
            m=np.vstack((first,second,tangent,P@(mean-mean.mean(0)),P@diff,q,residual))
            assert m.shape==(210,75)and np.isfinite(m).all()
            assert np.max(np.abs(m.sum(1)))<1.e-5
            result.append(m.T)
    return torch.as_tensor(np.stack(result),dtype=torch.float32)


class Shell(Chord):
    def __init__(self,name,d=192):
        super().__init__("FullSlope",d)
        self.name=name
        assert name in MOMENTS
        self.register_buffer("jets",instruments(),persistent=False)
        self.jet=nn.Linear(210,d,bias=False)
        self.evidence=dense(2*d+12,d,d)
        self.mix=dense(d,d,4)
        # A gated signed basis keeps the target in physical units.
        self.weights=dense(d,d,16)
        self.reroute=nn.Linear(d,16,bias=False)

    def estimate(self,p):
        f,g,delta,j,unit=self.charts(p)
        z=f[:,:,:75]
        h=torch.bmm(z,self.jets.index_select(0,p[:,75].long()))
        # Recover the same relative velocity normalization as the original.
        velocity=scale(z[:,:,9:27]-z[:,:,:18])
        span,curve,accel,mean,drift,plane,local=h.split([16,16,16,6,6,75,75],2)
        span,curve,accel,drift,local=[a/velocity for a in (span,curve,accel,drift,local)]
        jet=(span,curve-span,accel,mean,drift,plane,local)
        if self.name=="NoPlane":jet=jet[:3]+(mean*0.,drift,plane*0.,local)
        if self.name=="NoMemory":jet=jet[:2]+(accel*0.,)+jet[3:]
        if self.name=="NoLocal":jet=jet[:-1]+(local*0.,)
        motion=scale(local,.005)/scale(plane,.005)
        level=scale(mean,.01)
        diag=torch.cat([scale(w,.008).log()*.25 for w in jet]+[
               motion.log()*.25,level.log()*.25,(drift*mean).mean(2,True).asinh(),
               (accel*span).mean(2,True).asinh(),(local*plane).mean(2,True).asinh()],2)
        if self.name=="NoSpeed":diag=0.*diag
        if self.name in ("NoMemory","NoPlane","NoLocal"):
            # Remove cross-summary evidence in each channel removal test.
            diag=torch.cat((diag[:,:,:7],0.*diag[:,:,7:]),2)
        raw=torch.cat([w/scale(w,.014) for w in jet],2)
        h=self.jet(raw)
        x=self.raw(f)
        t=self.edge(delta)
        s=self.even(torch.cat((x.square().log1p(),(x*t).asinh(),g),-1))
        e=self.evidence(torch.cat([(x*h).asinh(),(t*h).asinh(),diag],-1))
        if self.name=="NoTransport":e=e*0.
        s=s+e
        x=x+h
        for block in (self.mid,self.end):x,s=block(x,s,"NoProduct")
        body=self.direct(x)+self.route(t*(1.+s.tanh()))
        body=body+self.reroute(h)*self.weights(s).tanh()
        scale0=j.clamp(.04,2.)
        body=body.mean(2,True)+centered(body)*scale0
        a=self.mix(s).tanh()
        jets=a[:,:,:1]*span+a[:,:,1:2]*(curve-span)+a[:,:,2:3]*accel
        if self.name=="NoResidual":jets=jets*0.
        if self.name=="NoMemory":jets=a[:,:,:1]*span+a[:,:,1:2]*(curve-span)
        if self.name=="OnlyJets":body=body*0.
        values=self.back(body+jets)
        weights=self.back(self.logits(s)+a[:,:,3:])
        result=(values*weights.softmax(1)).sum(1)
        return result,unit
