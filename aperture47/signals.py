"""Alternative source ensemble. The same 215,040 rows and no target examples."""
import math
import torch
from interval46 import simulate as S


def ensemble(xyz,key,seed,n):
    assert 7<=key<15
    rng=torch.Generator(device=xyz.device).manual_seed(seed)
    def rand(lo=0.,hi=1.,m=1):
        return torch.rand(n,m,device=xyz.device,generator=rng)*(hi-lo)+lo
    def norm(m=1):
        return torch.randn(n,m,device=xyz.device,generator=rng)
    def log(lo,hi):
        return rand(math.log(lo),math.log(hi)).exp()
    def phase():return rand(-math.pi,math.pi)
    x,y,t=xyz
    stretch=log(.63,1.59)
    x,y=x*stretch,y/stretch
    # Grid includes two future frames for training responses only.
    time=(xyz[2]+2).long()
    t=t[None]
    if key in (7,8,9):
        # Spherical shells, thin-plate dispersion and incidence cones.
        k=log(.35,4.5)
        omega=log(.19,3.9)
        shape=rand(.06,.95)
        band=rand(.13,1.)
        u=phase()
        spread=log(.12,2.8)
        z=0.
        for j in range(28):
            direction=phase() if key==7 else (u+spread*norm())
            d=x*direction.cos()+y*direction.sin()
            cos_elevation=1. if key==8 else (1.-rand(-1.,1.).square()).sqrt()
            w=1.+band*rand(-.94,.19)
            ph=d*k*cos_elevation*(w.sqrt()if key==8 else w)
            # Interference can produce a very low coherent component.
            z=z+norm()*(ph-w*omega*t+phase()).cos()
        z=z*.27
        if key==8:
            angle=phase()
            d=x*angle.cos()+y*angle.sin()
            z=z*torch.exp(-.5*((d*k-t*omega*2.+norm()*4.)*shape*.31).square())
        f=z*torch.exp(-log(.0001,.12)*t)
    else:
        # Random fields of independent innovations, with dynamical memory
        # ranging from fast renewal to coherent advection. Include curved
        # narrow boundaries and nonstationary backgrounds.
        rate=log(.02,1.9)
        theta=phase()
        q=x*theta.cos()+y*theta.sin()
        r=y*theta.cos()-x*theta.sin()
        w=log(.036,1.25)
        anis=log(.36,1.7)
        total=0.
        refresh=(key in (10,11,12))
        for j in range(22):
            k=w*log(.42,2.5)
            angle=phase()
            amp=norm()
            d=(q*angle.cos()+r*anis*angle.sin())*k
            if refresh:
                # The increments at h=2 are exchangeable conditional
                # on the field parameters and observed history.
                off=rand(-math.pi,math.pi,5).index_select(1,time)
            else:
                off=phase()+rate*t*(norm()*.26+angle.cos())*(1.+r*rand(-.12,.12))
                if key==14:off=off+rand(-1.,1.,5).index_select(1,time)*rate
            total=total+amp*(d+off).sin()
        z=total*.29
        if key in (11,13):
            z=torch.tanh((z+norm()*.6)*log(1.,14.))
        if key in (12,14):
            z=torch.exp(-((z+norm()*.65)*log(.6,8.)).square())
        # A steep mean profile or steady spatial pattern may be more
        # energetic than the change that the sensors need to infer.
        profile=norm()*(q*.10)+norm()*(r*w+phase()).cos()
        mix=log(.0001,1.2 if key in (11,12)else 5.)
        f=z+profile*mix
    report=f[:,:75]
    noise=log(.00002,.055)*report.std(1,keepdim=True)
    report=report+noise*norm(75)
    y=torch.diff(f[:,75:].reshape(n,4,16),dim=1)
    return torch.cat([report,y.flatten(1)],1)


@torch.no_grad()
def source(layout,device="cuda",reps=14,n=1024):
    xyz=S.xyz_for(layout,device)
    a=[]
    for i in range(reps):
        for k in range(15):
            value=(S.draw if k<7 else ensemble)(xyz,k,4784471+k*101+i,n)
            a.append(value)
    data=torch.cat(a)
    assert data.shape==(15*reps*n,123)and torch.isfinite(data).all()
    return data
