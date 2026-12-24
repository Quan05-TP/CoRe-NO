"""Transfer of a signed response with two tests of exterior support.

Use a bank conditional on levels to infer a launch, a second bank on
measured changes to infer a directed response. Common kernels are shared
between the learned and direct controls. Decisions are deterministic
per trajectory.
"""
import numpy as np
import torch
from torch import nn
from . import recovery as B, increments as E
D=B.D


def subbank(mode):
    # One transparent grid for all scalar channels and conventions.
    return [r for r in E.bank(mode)if r[0][1] in (.17,.48,1.3)
            and r[0][3] in (.6,2.,3.,5.) and r[0][4] in (0.,.23,.42)
            and r[0][-1] in (.004,.22,2.)]


class OnEdges(nn.Module):
    def __init__(self,mode):
        super().__init__()
        parts=subbank(mode)
        _,a=E.graph(mode)
        def save(k,t):
            self.register_buffer(k,torch.from_numpy(np.ascontiguousarray(t)),persistent=False)
        n=len(a)
        save("delta",a.T)
        save("volume",np.asarray([r[2]for r in parts],float))
        save("settings",np.array([r[0]for r in parts],float))
        for j,k in ((1,"precision"),(3,"map")):
            z=np.stack([r[j]for r in parts])
            save(k,z.transpose(1,0,2).reshape(n,-1))

    def forward(self,x):
        dx=x.double()@self.delta
        n=dx.shape[1]
        a=dx/dx.square().mean(1,keepdim=True).clamp_min(1.e-36).sqrt()
        norm=((a@self.precision).view(-1,len(self.volume),n)*a[:,None]).sum(2)
        evidence=-.5*(self.volume+n*(norm/n).clamp_min(1.e-10).log())
        weights=torch.softmax(.2*evidence,dim=1)
        theta=weights@self.settings
        proposals=(dx@self.map).view(len(x),-1,16)
        pred=(weights.unsqueeze(-1)*proposals).sum(1)
        return pred,theta,evidence.max(1,keepdim=True).values


def spatial(v,basis,owner):
    return ((v@basis.T).square()@owner).clamp_min(1.e-32).sqrt()


class Rule(B.Rule):
    def __init__(self,mode,data,name):
        super().__init__(mode,data,name)
        self.rates=OnEdges(mode)

    def cues(self,x):
        e,u,d,props,rate,delta=super().cues(x)
        mu,theta,confidence=self.rates(x)
        return e,u,(d,mu,theta,confidence),props,rate,delta

    def forecast(self,e,u,aux,props,rate,delta,net,t,weak):
        # The model is never told whether the signal is pressure,
        # velocity, potential temperature or another scalar.
        name=self.style
        d,mu,theta,confidence=aux
        if name=="Original":
            return super().forecast(e,u,d,props,rate,delta,net,t,weak)
        t=t.double().clamp(0.,1.)
        p=net.double()
        weak=weak.double()
        train,wave,flow,rough=e.split(1,1)
        speed,phase,width,roll=props.split(1,1)
        axis,tempo,shift,size,freq,noise=theta.split(1,1)
        sig=torch.sigmoid
        # Posterior energy of the training model against local alternatives.
        # The fast branch should not cross to the slow regime when
        # compression is an effect of a resonant global standing wave.
        win=wave-torch.maximum(train,torch.maximum(flow,rough))
        g=sig((win-18.)/2.)
        regular=sig((train-44.)/8.)*sig((train-rough+9.)/6.)*sig((train-flow+23.)/6.)
        slow=sig((train-88.)/6.)+sig((.14-delta)/.018)
        slow=slow.clamp_max(1.)
        # Distinguish absence of support from a time step shorter
        # than that available in training. Compare measured increments
        # with the drift induced from levels at a second scale.
        coherent=sig((flow-rough-10.)/3.)*sig((width-1.52)/.12)
        local=coherent/(1.+(delta/.073)**6)
        if name=="NoWave":
            g=g*0.
        if name=="NoSupport":
            regular=slow=regular*0.+1.
        if name=="NoDrift":
            local=local*0.
        if name=="Blunt":
            local=coherent
        if name=="Diffuse":
            p=t*u[:,0]+(1.-t)*weak
        levels=D.bounded(u[:,2],1.8*rate)
        edges=D.bounded(mu,1.5*rate)
        waves=D.bounded(u[:,1],3.*rate)
        if name=="NoBand":
            edges=edges.mean(1,keepdim=True).expand_as(edges)
            levels=levels.mean(1,keepdim=True).expand_as(levels)
        if name=="Edges":
            levels=edges
        if name=="Levels":
            edges=levels
        # Unresolved increments: put less weight on a calibrated rate
        # emulator when its correlation length is close to the stencil.
        clean=sig((confidence-44.)/9.)*sig((.35-noise)/.08)
        short=slow*(1.-local)*(1.-t)
        w=(1.-g)*(regular*t+short)
        h=(1.-g)*local*(1.-t)
        mass=torch.cat((w,g,h,1.-w-g-h),1)
        if name=="Max":
            mass=nn.functional.one_hot(mass.argmax(1),4).to(mass)
            w,g,h,_=mass.split(1,1)
        concentration=mass[:,:3].square().sum(1,keepdim=True)
        eps={"Small":.03,"Large":.32}.get(name,.125)
        margin=.72+.28*concentration
        # Use differences of conditional means as allowed errors.
        # A coherent slow roll has two independent constructions from
        # the same measurements, which need not agree in every band.
        a=levels+.32*clean*(edges-levels)
        b=levels+.74*clean*(edges-levels)
        if name=="Independent":
            a,b=levels,edges
        base=w*p+g*waves+h*a
        other=w*(p-eps*t*(p-weak))*margin+g*waves+h*b*margin
        if name=="Control":
            other=base
        out,ratio=D.action(base,other,self.basis,self.owner,name)
        if name=="NoCorrection":
            out=p
        if name=="Alternative":
            out=other
        if name=="Shrink":
            out=.875*base
        if name=="Average":
            out=(base+other)*.5
        info=torch.cat([e,props,mass,t,rate,concentration,ratio.mean(1,keepdim=True)],1)
        return out,base,other,info
