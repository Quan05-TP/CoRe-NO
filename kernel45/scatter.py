"""Alternative synthetic training laws. Same observations and labels as H43.

Keep all nonlinear convection runs and pulse trains. Reserve a fixed
number of rows for a richer variety of delayed waves and scalar motion.
No training row is drawn from a development or test file.
"""
import math
import torch
from design43 import diversity as G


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
                # Independent random phases across snapshots. Given
                # parameters and all reports the signed change is symmetric.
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
    # Perturb only the acquired channels. For key 6 include iid
    # phase offsets exactly uniform, see exchangeability check.
    data=G.wraps(f)
    unit=f[:,:355].std(1,keepdim=True)
    data[:,:355]+=unit*log(.000025,.083)*normal(355)
    return data


@torch.no_grad()
def source(base,device="cuda",mode="rich"):
    if mode=="base":return G.bank(base,device)
    assert mode in ("rich","waves","transport")
    xyz=G.coordinates(device)
    original=G.bank(base,device)
    # All 124,416 original thermal and wave experiments are unchanged.
    # So is the first third of each supplemental block.
    a=original[124416:].view(7,18,1024,371)
    for key in range(7):
        if (mode=="waves" and key>=3)or(mode=="transport" and key<3):continue
        for i in range(6,18):
            a[(key+4)%7,i]=draw(xyz,key,4526993+key*71+i)
    assert original.shape==(253440,371) and torch.isfinite(original).all()
    return original
