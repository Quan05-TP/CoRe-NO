"""Shared simulated trajectories. Exterior reads precede the scoring process."""
import math
import torch
from .geometry import CORE,points


def xyz_for(layout,device):
    v=[(i-9.5,j-9.5,k)for k in (-2,-1,0)for i,j in points(layout)]
    v.extend((i-9.5,j-9.5,k)for k in (-1,0,1,2)for i,j in CORE)
    assert len(v)==139
    return torch.tensor(v,device=device,dtype=torch.float32).T.contiguous()


def draw(xyz,key,seed,n=1024):
    x,y,t=xyz
    rng=torch.Generator(device=xyz.device).manual_seed(seed)
    def rand(a=0.,b=1.):
        return torch.rand(n,1,device=xyz.device,generator=rng)*(b-a)+a
    def normal(p=1):
        return torch.randn(n,p,device=xyz.device,generator=rng)
    def log(a,b):
        return rand(math.log(a),math.log(b)).exp()
    def phase():
        return rand(-math.pi,math.pi)
    stretch=log(.65,1.54)
    x,y=x*stretch,y/stretch
    t=t[None,:]
    if key<3:
        # An unknown radial power spectrum. A narrow line, a broad
        # band and tilted source spectra are all supported.
        k=log(.16,3.8)
        omega=log(.25,3.54)
        axis=phase()
        width=rand(.06,1.) if key==1 else 1.
        sharp=log(.40,3.5)
        a=rand(.08,.93)
        low=rand(0.,.9) if key==1 else rand(.002,.23)
        w=rand(.63,1.1)
        nfreq=(36,22,18)[key]
        f=0.
        for j in range(nfreq):
            theta=(phase() if key!=1 else axis+width*normal())
            ray=(x*theta.cos()+y*theta.sin())*k*(1.-rand(-1.,1.).square()).sqrt()
            frac=low+(1.-low)*rand().pow(sharp)
            d=frac*(ray-omega*t)+phase()
            f=f+normal()*d.sin()/math.sqrt(nfreq)
        if key==2:
            # Six specular arrivals including a possibly dominant front.
            start=rand(-6.,11.)
            z=0.
            for j in range(6):
                theta=phase()
                along=(x*theta.cos()+y*theta.sin())*k*(1.-rand(-1.,1.).square()).sqrt()
                r=log(13.,140.)
                radius=(r.square()-2.*r*along+k.square()*(x*x+y*y)).clamp_min(.01).sqrt()
                tau=w*(omega*t+start+r-radius-j*rand(.7,4.))
                pulse=torch.sinc(tau/math.pi)*torch.exp(-.5*(tau*log(.033,.18)).square())
                z=z+pulse*r/radius*(1. if j==0 else normal()/math.sqrt(j+1))
            f=z+f*.32*a.square()
        f=f*torch.exp(-rand(.0,.082)*t)
    else:
        # A scalar stirred by a random mean current, shear and dispersive
        # modes in a stratified background. Vary relative scales per row.
        angle=phase()
        k=log(.12,1.7)
        rate=log(.017,1.65)
        q=x*angle.cos()+y*angle.sin()
        r=y*angle.cos()-x*angle.sin()
        h=log(.2,1.55)
        shear=rand(-.21,.21)
        vx=rate*(1.+shear*r)
        if key==4:vx=rand(-.1,.1)*rate
        adv=k*q-vx*t
        mix=log(.035,1.5)
        f=0.
        for j in range(17):
            u=phase()
            freq=log(.31,2.57)
            z=freq*(u.cos()*adv+u.sin()*k*r*h)
            shift=phase()
            if key!=6:
                z=z+normal()*rate*mix*t
                wave=(z+shift).cos()
            else:
                # Independent random phases across snapshots. Future
                # snapshots are exchangeable conditional on the parameters.
                shifts=torch.rand(n,7,device=xyz.device,generator=rng)
                shifts=shifts.index_select(1,(xyz[2]+4).long())*(2.*math.pi)
                wave=(z+shifts+shift).cos()
            f=f+normal()*wave
        f=f*.34
        if key in (5,6):
            gain=log(.48,3.25)
            u=f*gain-rand(-.9,.9)
            f=torch.where(rand()<.55,u.tanh(),torch.exp(-u.square()))
        if key in (3,4):
            slope=normal()*log(.01,2.)
            bias=phase()
            f=f+slope*r*.1+normal()*.3*(r*.37+bias).sin()

    report=f[:,:75]
    unit=report.std(1,keepdim=True)
    report=report+unit*log(.000025,.083)*normal(75)
    dy=torch.diff(f[:,75:].reshape(n,4,16),dim=1)
    return torch.cat([report,dy.flatten(1)],1)


@torch.no_grad()
def source(layout,device="cuda",reps=30,n=1024):
    xyz=xyz_for(layout,device)
    parts=[draw(xyz,key,4694993+key*71+i,n)for i in range(reps)for key in range(7)]
    a=torch.cat(parts)
    assert a.shape==(7*reps*n,123) and torch.isfinite(a).all()
    return a
