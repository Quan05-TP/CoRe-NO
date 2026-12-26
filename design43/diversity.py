"""Extra source-only histories of advected scalars, vortices and delayed pulses.

Every reader receives the same synthetic bank. The physical parameters,
family identifiers, pulse centers and scales are hidden. All fields are
generated before training starts and before any test observations.
"""
import math
import torch
import numpy as np
from . import laboratory as L


def coordinates(device):
    p=L.geometry(L.rolls.Layer(13000.,.005,"cpu"))
    xyz=p.cpu().numpy().astype(float)
    xyz[:,:2]-=9.5
    return torch.tensor(xyz,device=device,dtype=torch.float32).T.contiguous()


def wraps(s):
    return torch.cat([s[:,:355],s[:,355:371]-s[:,371:]],1)


def draw(xyz,group,size,seed):
    device=xyz.device
    g=torch.Generator(device=device)
    g.manual_seed(seed)
    def rand(a=0.,b=1.):
        return a+(b-a)*torch.rand(size,1,device=device,generator=g)
    def rate(a,b):
        return rand(math.log(a),math.log(b)).exp()
    x,y,t=xyz
    if group in (0,1):
        # A field of moving eddies under a nonzero mean current. The
        # observation can be a single velocity component or a passive
        # scalar. The curl is evaluated in physical space on both sides.
        dx=rate(.44,1.75)
        dt=rate(.15,2.8)
        speed=rate(.034,2.7)
        vt=speed*t*dt
        u=rand(-math.pi,math.pi)
        x,y=dx*x-vt*u.cos(),dx*y-vt*u.sin()
        direction=rand(0.,math.pi)
        ax=direction.cos()
        ay=direction.sin()
        w=rate(1.3,8.)
        nu=rate(.0006,.064)
        field=0.
        for k in range(14):
            radius=w*rate(.24,1.3)
            z=x-rand(-11.,11.)-vt*rand(-.52,.52)
            q=y-rand(-11.,11.)-vt*rand(-.52,.52)
            r2=radius.square()+nu*(t+5.)
            r=(z.square()+q.square())/r2
            amp=rand(-1.,1.)
            if group==0:
                field=field+amp*(ay*z-ax*q)*(-.5*r).exp()/r2.sqrt()
            else:
                field=field+amp*(-.5*r).exp()
        field=field+rand(-.025,.025)*(dx*xyz[0])
        noise=rate(.0007,.105)
    elif group in (2,3):
        # Nearly planar advection and diffusion of a superposition of
        # Fourier modes. Latent out-of-plane motion decorrelates phases.
        angle=rand(-math.pi,math.pi)
        vx=angle.cos()
        vy=angle.sin()
        vz=rand(-.83,.83)
        dt=rate(.005,2.5)
        k0=rate(.052,.77)
        heat=rate(.002,.25)
        field=0.
        for k in range(16):
            a=rand(-math.pi,math.pi)
            z=rand(-1.,1.)
            freq=k0*rate(.51,4.)
            u,v=freq*a.cos(),freq*a.sin()
            phase=u*x+v*y-dt*t*(vx*u+vy*v+vz*z*freq)
            decay=(-heat*(freq.square()+(z*freq).square())*dt*(t+4.)).exp()
            field=field+rand(-1.,1.)*decay*(phase+rand(-math.pi,math.pi)).cos()
        if group==3:field=field+rand(-.5,.5)*x
        noise=rate(.00005,.071)
    else:
        # Image sources on a common sampling clock. Keep both diffuse
        # interference and trajectories containing only a direct path.
        dt=rate(.75,4.1)
        start=rand(-13.,12.)
        slope=rate(.65,1.33)
        band=rate(.21,.43)
        length=rate(6.,13.)
        field=0.
        for k in range(1 if group==4 else 11):
            direction=rand(-math.pi,math.pi)
            q=(1.-rand(-1.,1.).square()).sqrt()*slope
            rho=rate(14.,156.)
            u=q*(direction.cos()*x+direction.sin()*y)
            distance=(rho.square()+slope.square()*(x*x+y*y)-2*rho*u).clamp_min(.5).sqrt()
            travel=distance-rho
            phi=t*dt-travel-start-(0. if k==0 else rand(.0,9.)+.74*k)
            envelope=(torch.cos((phi/length).clamp(-1.,1.)*math.pi)+1.)*.5
            gain=1. if k==0 else rand(-1.,1.)/k**.28
            field=field+gain*torch.sinc(band*phi)*envelope*(rho/distance)
        if group==6:
            for k in range(8):
                w=rate(.18,1.97)
                direction=rand(-math.pi,math.pi)
                q=rand(-1.,1.)
                field=field+rand(-.076,.076)*(w*(q*(direction.cos()*x+direction.sin()*y)-t*dt)
                                                 +rand(-math.pi,math.pi)).cos()
        noise=rate(.00005,.063)
    assert field.shape==(size,387)
    amp=field[:,:355].std(1,keepdim=True)
    perturb=torch.randn(size,355,generator=g,device=device)*noise*amp
    result=wraps(field)
    # Sensor noise is applied to observations only.
    result[:,:355]+=perturb
    return result


@torch.no_grad()
def supplement(seed,device="cuda",size=1024,count=16):
    xyz=coordinates(device)
    t=[torch.cat([draw(xyz,j,size,seed+101*j+i)for i in range(count)]) for j in range(7)]
    v=torch.cat(t)
    assert v.shape==(size*count*7,371) and torch.isfinite(v).all()
    return v


def bank(base,device="cuda"):
    from . import reference as V
    return torch.cat([V.data(base,device),supplement(4382215,device,count=18)])


def sample(base,device="cuda"):
    from . import waves
    x,m=waves.load(base/"physics",1)
    g=supplement(4384179,device,size=576,count=1)
    return np.concatenate([x,g.cpu().numpy()]),m


def measure(x,p,m):
    from .pilot import summary
    a=summary(x[:len(m),355:],p[:len(m)],m)
    y=x[len(m):,355:].reshape(7,576,16).astype(float)
    z=p[len(m):].reshape(y.shape).astype(float)
    err=lambda v:np.linalg.norm(v,axis=-1).mean(1)
    r=err(z-y)/err(y)
    return np.array([a[0],a[1],np.mean(r[:4]),np.mean(r[4:]),*a[2:],*r])
