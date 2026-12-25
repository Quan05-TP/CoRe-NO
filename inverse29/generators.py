"""Analytic training trajectories shared by all extended comparisons.

Training examples are not estimates of an experimental initial state.
They are randomized hypotheses, sampled before any score is available.
Every latent field can be evaluated on the exact space-time stencil,
including all supervised strip coordinates. No simulator parameters,
unmeasured waves, or unobserved histories are given to the reader.
"""
import numpy as np
import torch
from continuum25 import intake as I


def grid(mode):
    s=I.sites()[I.arrays()[mode]]
    a=np.indices((4,4,10)).reshape(3,-1).T[:,[1,2,0]]+np.array([8,5,-1])
    g=np.vstack((s,a,a-[0,0,1])).astype("f4")
    assert g.shape==(395,3)
    g[:,:2]-=9.5
    return g


class Draw:
    def __init__(self,mode,device,seed):
        self.device=device
        self.rng=torch.Generator(device=device).manual_seed(int(seed))
        self.x,self.y,self.t=torch.as_tensor(grid(mode).T,device=device).split(1,0)
        self.steps=torch.tensor([[-1.,1.,-1.,1.]],device=device)[...,None]
        self.types=torch.tensor([[-1.,-1.,1.,1.]],device=device)[...,None]

    def unit(self,n):
        return torch.rand((n,1,1),device=self.device,generator=self.rng)

    def span(self,n,a,b):
        return a+(b-a)*self.unit(n)

    def sign(self,n):
        return 2.*(self.unit(n)>.5).float()-1.

    def normal(self,n):
        return torch.randn((n,1,1),device=self.device,generator=self.rng)

    def arrange(self,n):
        side=self.unit(n)>.5
        return (torch.where(side,self.x,self.y)*self.sign(n),
                torch.where(side,self.y,self.x)*self.sign(n))

    def observe(self,a,amp,base,noise):
        # Read raw states then difference only the supervised strip.
        n=len(a)
        assert a.shape==(n,4,395)
        z=amp*a
        x=z[:,:,:75]
        eps=torch.randn((n,1,75),device=x.device,generator=self.rng)
        x=base+x+(amp*noise)*eps
        y=z[:,:,75:235]-z[:,:,235:]
        return torch.cat((x,y),2)

    def pulse(self,n):
        x,y=self.arrange(n)
        depth=self.span(n,9.5,29.)
        offset=self.span(n,-10.,10.)
        velocity=self.span(n,.59,2.47)
        center=self.span(n,-3.5,3.5)
        f=self.span(n,.73,2.66)
        carrier=self.span(n,.33,.78)
        direction=self.sign(n)
        jump=self.span(n,.018,.12)
        phase=self.span(n,-.9,.9)
        perturbed=velocity*(1.+self.steps*jump)
        d0=((x-offset).square()+(y+depth).square()).sqrt()
        dist=(d0-(offset.square()+depth.square()).sqrt())/perturbed
        bend=self.normal(n)*.13*(x/6.).square()
        d=dist-self.t+center+bend
        freq=f*(1.+self.span(n,.05,.24)*self.types)
        def wave(t):
            a=t*freq
            return torch.exp(-.5*(carrier*a).square())*torch.cos(a+phase)
        p=wave(d)
        # Weaker delayed paths, oblique fronts and different spreading.
        q=wave(d+self.span(n,1.15,5.9)+.46*self.normal(n)*x)
        w=wave(d*self.span(n,.8,1.2)+self.span(n,.5,3.1)+.4*self.normal(n)*y)
        z=direction*(p+q*self.normal(n)*.19+w*self.normal(n)*.125)
        z=z*(d0/depth).clamp(.2,3.).pow(-self.span(n,0.,.93))
        return self.observe(z,self.span(n,.018,.15),0.,self.span(n,-6.,-1.65).exp())

    def roll(self,n):
        x,y=self.arrange(n)
        rate=self.span(n,-4.8,.28).exp()
        u=self.normal(n)*rate
        v=.68*self.normal(n)*rate
        phase_change=self.steps*self.span(n,.03,.33)
        ratio=self.types*self.span(n,.015,.21)
        field=0.
        level=self.normal(n)
        for j in range(12):
            s=self.span(n,.1,.55) if j<5 else self.span(n,.43,1.95)
            a=self.normal(n)*s
            b=self.normal(n)*s
            ang=self.span(n,-3.1416,3.1416)
            w=1. if j<5 else self.span(n,.54,2.03)
            speed=(u*a+v*b)*w
            freq=speed*(1.+phase_change)+self.normal(n)*rate*.18
            delta=self.t*freq
            shape=self.types*.0 if j<5 else ratio
            shape=shape*rate*self.t*.21
            field=field+(self.normal(n)/(1.+3.*s))*torch.cos(
                a*x+b*y+ang-delta+shape+.025*level*torch.sin(.41*x+.27*y-.37*delta))
        # A spatial mean profile may be stationary while fluctuations move.
        z=field+.34*level*y/5.
        return self.observe(z,self.span(n,.021,.14),.5,rate*self.span(n,-6.,-1.4).exp())

    def periodic(self,n):
        power=self.span(n,1.,4.)
        c=self.span(n,.44,3.36)
        launch=self.span(n,3.,17.)
        velocity=self.normal(n)*.33
        omega=c*.3141592654*(1.+self.steps*self.span(n,.018,.15))
        alpha=launch+self.types*self.span(n,.1,1.2)
        z=0.
        for j in range(14):
            a=self.span(n,-(3. if j<7 else 8.),3. if j<7 else 8.).round()
            b=self.span(n,-(3. if j<7 else 8.),3. if j<7 else 8.).round()
            a=torch.where((a==0)&(b==0),torch.ones_like(a),a)
            r=(a.square()+b.square()).sqrt()
            plane=torch.cos(.3141592654*(a*self.x+b*self.y)+self.span(n,-3.1416,3.1416))
            angle=omega*r*(self.t+alpha)
            z=z+plane*(torch.cos(angle)+velocity*torch.sin(angle)/r)*self.normal(n)/r.pow(power)
        return self.observe(z,self.span(n,.02,.15),0.,self.span(n,-7.,-3.6).exp())


@torch.no_grad()
def bank(mode,n,device="cuda",seed=9544667):
    engine=Draw(mode,device,seed)
    z=[]
    for family in (engine.pulse,engine.roll,engine.periodic):
        out=torch.empty(n,4,235,device=device)
        for p in out.split(1536):
            p.copy_(family(len(p)))
        assert torch.isfinite(out).all() and out.abs().max()<20.
        z.append(out)
    return z
