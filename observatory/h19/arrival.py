"""Trace-conditional complex propagator with a common arrival clock.

The observation front controls a travel delay per family and projections
between transverse harmonics. Forward and reflected packets use opposite
longitudinal phase shifts. Predictions are telescoped unit differences of
a single complex field evaluated at arbitrary saved-frame midpoints.
"""
import math
import torch
from torch import nn
from ..h15 import reader,operator
from ..h17 import propagation as P, ascent


class Arrival(ascent.Flow):
    def __init__(self,name,kind,data,h=192,k=32):
        plan=reader.geometry(name)
        super().__init__(plan,data["fit"],reader.group(name),"Joint",h,k)
        del self.map
        self.rule=kind
        self.k=k
        self.action=None
        p=P.locations()
        q,f=P.harmonics(k)
        # Orientation-specific travel starts in the nearest measurement row.
        # Two real transverse channels share a phase clock.
        basis=(math.pi/10.*q.T[:,:,None]*(torch.arange(10)+.5)).cos()
        omega=f[:,2]
        kappa=f[:,:2]
        operator.register(self,dict(basis=basis,omega=omega,kappa=kappa,
                     depths=torch.arange(1,11).float(),times=p.view(5,100,3)[:,0,0]))
        self.wave=nn.Linear(h,k*4)
        self.speed=nn.Linear(h,k*4)
        self.step=nn.Parameter(torch.zeros(k,3))
        self.wave.bias.data.zero_()
        self.wave.weight.data.mul_(.21)
        self.speed.weight.data.mul_(.25)
        self.speed.bias.data.zero_()

    def factors(self,h):
        shape=(*h.shape[:2],self.k)
        a=self.wave(h).reshape(*shape,2,2)
        delay,rate,split,rot=self.speed(h).reshape(*shape,4).unbind(-1)
        if self.rule=="Fixed" or self.action=="fixed" or getattr(self,"constant_rate",False):
            delay,rate=0.*delay,0.*rate
        delay=1.+.40*delay.tanh()
        rate=1.+.67*rate.tanh()
        # Both products share the same phase velocity adjustment.
        delta=self.step.tanh()
        w=(self.omega+.27*delta[:,2])*rate
        phase=(self.kappa.T+.39*delta[:,:2].T)*delay.unsqueeze(-2)*rate.unsqueeze(-2)
        if self.rule=="Flat" or self.action=="flat":phase=phase*0.
        if self.action=="reverse" or self.rule=="Reverse":phase=-phase
        # The signed rotation moves energy between the two scales.
        # The final readout uses the *same* orientation in both channels.
        if self.rule=="Separate" or self.action=="separate":rot=rot*0.
        if self.rule=="Mixed" or self.action=="mixed":split=split*0.
        s=rot.tanh()
        alpha=(1.-s*s)/(1.+s*s)
        beta=2.*s/(1.+s*s)
        u,v=a.unbind(-2)
        aa=u*alpha.unsqueeze(-1)+v*beta.unsqueeze(-1)
        bb=v*alpha.unsqueeze(-1)-u*beta.unsqueeze(-1)
        return torch.stack((aa,bb),-3),phase,w,split.tanh(),alpha,beta


    def propagation(self,h,time=None,depth=None):
        if time is None:time=self.times
        if depth is None:depth=self.depths
        a,k,w,r,ca,sa=self.factors(h)
        # R(t,d) = Re [a exp(i w t)(cos(kd) - i r sin(kd))].
        # A symmetric incident/reflected field has r=0. A directional
        # field is recovered at r=+1 or -1.
        arg=k.unsqueeze(-1)*depth
        z=w.unsqueeze(-1)*time
        if self.rule=="Frozen" or self.action=="frozen":z=z*0.
        # Differentiate a single moving potential over one frame, using
        # sinc-normalized velocity units to avoid low-frequency underflow.
        scale=torch.sinc(w*(.5/math.pi))
        c=z.cos()*scale.unsqueeze(-1)
        s=z.sin()*scale.unsqueeze(-1)
        a1,a2=a.unbind(-1)
        real=a1.unsqueeze(-1)*c.unsqueeze(-3)-a2.unsqueeze(-1)*s.unsqueeze(-3)
        imag=a1.unsqueeze(-1)*s.unsqueeze(-3)+a2.unsqueeze(-1)*c.unsqueeze(-3)
        cos=arg.cos()
        sin=arg.sin()*r.unsqueeze(-2).unsqueeze(-1)
        # Apply the two quadratures before summing over carriers.
        response=(real.unsqueeze(-1)*cos.unsqueeze(-2)+imag.unsqueeze(-1)*sin.unsqueeze(-2))
        # Return to the physical scale basis. With coincident phases
        # the two rotations cancel, irrespective of the gate.
        u,v=response.unbind(2)
        ca,sa=ca[...,None,None],sa[...,None,None]
        return torch.stack((ca*u-sa*v,sa*u+ca*v),2)

    def field_at(self,h,time=None,depth=None):
        v=self.propagation(h,time,depth)
        b,g,_,k,t,d=v.shape
        # [batch,orientation,time,transverse,normal]
        mat=self.basis.flatten(0,1)
        out=v.reshape(b,g,2*k,t*d).transpose(2,3)@mat
        return out.view(b,g,t,d,10).transpose(3,4).flatten(2)/math.sqrt(k)
    def decode(self,h,scale,count=0):
        signed=scale*self.sign[None,:,None]
        if count:
            field=self.field_at(h)
            c=field[:,:,self.central]
            f=field[-count:].gather(2,self.order.expand(count,-1,-1))
            aux=(f*signed[-count:]).mean(1)
        else:
            field=self.field_at(h,self.times[-1:],self.depths[3:7])
            c=field.view(len(field),self.g,10,4)[:,:,3:7].flatten(2)
            aux=None
        parts=c.gather(2,self.output.expand(len(c),-1,-1))*signed
        return parts.mean(1),parts,aux
