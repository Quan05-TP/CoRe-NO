"""Single-trace phase references for propagation across an unobserved square.

Measurements (not the hidden field or its past) set the clock. All
coordinates are in saved frames and coarse sensor spacings. A shared
mode is interrogated on the observation intervals and propagated from
one face to every receiver. Modal envelopes are functions of the trace.
"""
import math
import torch
from torch import nn
import numpy as np
from ..h15 import operator,coherence,orbit
from ..h15.source import rms
from ..h17 import propagation as P,ascent
from . import bank as B,movement as D

def edges(plan,g):
    # Stay on one physical detector in both time slots, even on an
    # asymmetric acquisition stencil. D maps from same-trace units to
    # rates in saved frames. G carries the signed symmetry action.
    a,b,t=plan.T
    i,j=np.where(((plan[:,None,:2]==plan[None,:,:2]).all(2))&(t[:,None]>t[None,:]))
    order=np.array([k for k in range(len(i))if t[j[k]]==t[j[i==i[k]]].max()])
    i,j=i[order],j[order]
    step=t[i]-t[j]
    central=(t[i]+t[j])*.5
    D=(np.eye(len(t))[i]-np.eye(len(t))[j])/step[:,None]
    r=np.stack((a[i]-9.5,b[i]-9.5),1)
    rot=[np.diag(s)for s in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if g==8:rot+=[m[::-1]for m in rot[:4]]
    c=np.stack([r@R.T for R in rot])
    return [torch.from_numpy(x).float()for x in (D.T,c[:,:,0]+5.,c[:,:,1]+5.5,central,step)]

def toreal(z):
    return torch.stack(z,-1)

def multiply(a,b):
    u,v=a.unbind(-1)
    p,q=b.unbind(-1)
    return toreal((u*p-v*q,u*q+v*p))

def angle(phi):
    return toreal((phi.cos(),phi.sin()))

def pair(k):
    if k%2:raise ValueError(k)
    # Two tangential orders share one clock. Several packets can
    # describe the same orders at different frequencies and velocities.
    j=torch.arange(k//2,dtype=torch.float32)
    rank=(j*2.3529).long()%7
    p=torch.tensor([[0,1],[0,2],[1,3],[0,3],[0,4],[2,5],[1,2]])
    band=p[rank].flatten().float()
    w=(.13+1.01*((j+.85)*.62363%1.)**1.57).repeat_interleave(2)
    rate=(1.+1.1*((j+.37)*.337%1.)).repeat_interleave(2)
    direct=torch.where(j.long()%3==2,-1.,1.).repeat_interleave(2)
    normal=w*rate*direct+(.02+.08*band)
    return band,w,normal

RULES=("Registered","Counter","NoShift","NoClock","Unlinked","Sideways",
       "Rigid","TimeOnly","Reverse","FreeClock","MatchedGate",
       "Force","Asymmetric","Neutral","Beacons","MixedGate","HalfTurn")

class Phases(nn.Module):
    def __init__(self,plan,g,h,rule,k):
        super().__init__()
        if rule not in RULES:raise ValueError(rule)
        self.rule,self.g,self.k=rule,g,k
        self.action=None
        d,x,y,t,dt=edges(plan,g)
        q,w,l=pair(k)
        basis=((math.pi/10.)*q[:,None]*(torch.arange(10)+.5)).cos()
        # For an instrument at the face, depth=0. The second row has
        # depth -1. An opposite receiver is on the far side at depth=11.
        aperture=(y.abs()<=1.01).float()
        if not aperture.sum(1).min()>0:raise ValueError("no observations")
        spatial=(math.pi/10.*q[None,None,:]*x[:,:,None]).cos()*aperture[:,:,None]
        spatial=spatial/torch.sqrt(.75+spatial.square().sum(1,keepdim=True))
        operator.register(self,dict(difference=d,transverse=spatial,basis=basis,
                w0=w,l0=l,depth=y,dt=dt,tick=t,
                clock=torch.tensor([-3.5,-1.5,-.5,.5,1.5]),
                range=torch.arange(1.,11.)))
        self.shift=nn.Parameter(torch.zeros(k,4))
        self.exchange=nn.Parameter(torch.zeros(k//2,3))
        self.mix=nn.Linear(h,4*k)
        self.mix.weight.data.mul_(.22)
        self.mix.bias.data.zero_()

    def spectrum(self):
        m=self.action or self.rule
        a,b,c,d=self.shift.tanh().unbind(1)
        w=self.w0*(1.+.72*a)
        l=self.l0+.56*b
        if m=="NoShift":l=l*0.
        if m=="Counter":l=-l
        if m=="NoClock":w=w*0.
        return w,l,.096+.093*c,.58*d

    def acquire(self,z):
        w,l,s,g=self.spectrum()
        m=self.action or self.rule
        a=z@self.difference
        a=a/(rms(a)+.00002)
        if m=="Unlinked":w=w.roll(3)
        if m=="Reverse":t=-self.tick
        else:t=self.tick
        if m=="TimeOnly":l=l*0.
        # Projection onto the actual, possibly irregular increments.
        f=angle(self.depth[...,None]*l-t[:,None]*w)
        aperture=torch.sinc(self.dt[:,None]*w/(2.*math.pi))*self.transverse
        mat=(f*aperture[...,None]).transpose(0,1).reshape(len(t),-1)
        meas=(a@mat).view(len(z),self.g,self.k,2)
        return meas/(.23+rms(meas.flatten(2)).unsqueeze(-1))

    def amplitudes(self,h,reference):
        m=self.action or self.rule
        coeff=self.mix(h).view(len(h),h.shape[1],self.k,2,2)
        drive,other=coeff.unbind(-2)
        branch=multiply(drive,reference)
        if m=="MatchedGate":
            neutral=toreal((rms(reference)[...,0],reference[...,0]*0.))
            branch=multiply(drive,neutral)
        if m=="HalfTurn":branch=-branch
        if m=="FreeClock":return other+drive
        if m=="Force":return branch
        if m=="Neutral":return other
        if m=="Asymmetric":
            return branch+multiply(other,toreal((reference[...,0],-reference[...,1])))
        if m=="Beacons":return branch+.25*other
        if m=="MixedGate":return .38*branch+other
        return branch+other

    def dictionary(self):
        m=self.action or self.rule
        w,l,s,disp=self.spectrum()
        d=self.range
        t=self.clock[:,None]
        # Shared complex mode across all durations and receivers.
        phase=w[:,None,None]*t-l[:,None,None]*d
        decay=(s[:,None,None]*d)**2
        # The envelope is a correlated Gaussian characteristic function.
        slow=.057*t
        var=decay+slow.square()+2.*disp[:,None,None]*s[:,None,None]*d*slow
        gain=(-.5*var).exp()*torch.sinc(w[:,None,None]/(2*math.pi))
        q=angle(-phase)*gain[...,None]
        a,b,c=self.exchange.tanh().unbind(1)
        theta=.68*a[:,None]+.32*b[:,None]*d+.11*c[:,None]*d.square()*.13
        if m=="Rigid":theta=theta*0.
        if m=="Sideways":theta=theta.detach()*0.+.4
        u,v=self.basis.view(self.k//2,2,10,1).unbind(1)
        co,si=theta[:,None].cos(),theta[:,None].sin()
        basis=torch.stack([co*u+si*v,co*v-si*u],1).reshape(self.k,10,10)
        atom=q.permute(0,3,1,2).unsqueeze(-2)*basis[:,None,None]
        return atom.reshape(2*self.k,500)/math.sqrt(self.k)

    def field(self,z,h,sign):
        ref=self.acquire(z)*sign[None,:,None,None]
        coeff=self.amplitudes(h,ref)
        return coeff.flatten(2)@self.dictionary()

class Model(ascent.Flow):
    def __init__(self,mode,fit,kind="Registered",h=112,k=24,depth=3):
        plan,g=D.makeplan(mode)
        super().__init__(plan,fit,g,"Free",h,k)
        self.variant=kind
        self.layers=self.layers[:depth]
        self.map=Phases(plan,g,h,kind,k*2)
        self.action=None

    def read(self,z):
        h,gain=self.encode(z)
        f=self.map.field(z,h,self.sign)
        y=f.gather(2,self.order.expand(len(h),-1,-1))*self.sign[None,:,None]
        return y.mean(1)*gain[:,0]
    def forward(self,z):
        return self.read(z)[:,self.central]

def objective(m,z,y,n,weight=.36):
    v=m.read(z)
    loss=operator.objective(v[:,m.central],y[:,:16])
    if n:
        obj=operator.objective
        a=v[-n:].view(n,5,100)
        t=y[-n:,16:516].reshape_as(a)
        loss=loss+.29*obj(a,t)+.0725*obj(a[:,2:]-a[:,1:-1],t[:,2:]-t[:,1:-1])
    return loss
