"""Phase of a spatially averaged, band-limited point source.

Build a tabulated Green function on a one-dimensional travel-time
coordinate and its quadrature. Include source derivative, the reflected
surface image in the small source-depth limit and finite aperture.
The declared bands are common priors, never provided per observation.
Lateral origin, orientation, gain, velocity profile and phase remain
ambiguous. The tabulation is an approximation, not a Devito solution.
"""
import torch
import math
from . import fronts
from inverse29.physics import geometry

BANDS=(6.,8.5,12.,17.5,25.)
RES=64.
HALF=4096


def grid(mode,device):
    a=torch.tensor(geometry(mode),device=device)
    a[:,:2]-=9.5
    return a


def table(device):
    # Travel time in sensor intervals. Integrate positive frequencies
    # at 0.05 Hz spacing. The two components span arbitrary constant phase.
    t=torch.arange(-HALF,HALF+1,device=device,dtype=torch.double)/RES
    bands=t.new_tensor(BANDS)[:,None]
    freq=torch.arange(1,621,device=device,dtype=torch.double)[None]/20.
    omega=.042*math.tau*freq
    f0=(bands+3.)*.5
    offset=(freq.square()-3.*bands)/((bands-3.)*freq)
    bandpass=1./(1.+offset**8)
    source=(freq/f0).square()*(-(freq/f0).square()).exp()
    # Far-field 2D pressure, near a free surface, has an extra sqrt(w).
    source*=freq.sqrt()*bandpass
    # Approximate bin-width filtering along and across a ray by an
    # axis-aligned rectangle with 5 effective wave speeds.
    speed=t.new_tensor([.62,.83,1.07,1.45,2.25])
    amp=torch.sinc(freq[:,None]*.042/speed[:,None])
    weights=source[:,None]*amp
    carrier=omega.T*t
    c=weights@carrier.cos()
    s=weights@carrier.sin()
    power=source.sum(1)[:,None,None]
    return torch.stack([c/power,s/power],-1).reshape(-1,len(t),2)


def parameters(n,device):
    q=torch.quasirandom.SobolEngine(15,scramble=True,seed=9113871).draw(n,dtype=torch.double).to(device)
    # Shared prior for source depth scaled into coarse cells.
    depth=torch.where(q[:,0]<.5,14.3,23.83333333333333)
    side=(q[:,1]>.95).double()
    sign=torch.where(q[:,2]>.965,-1.,1.)
    focus=(2.*q[:,3]-1.)*torch.where(q[:,4]<.435,.26,10.)
    typ=torch.floor(q[:,5]*len(BANDS)).long()
    peak=(q.new_tensor(BANDS)[typ]+3.)*.5
    t=torch.where(q[:,6]<.54,20.,torch.where(q[:,6]<.79,22.,16.+9.*q[:,7]))
    scale=.042*depth/1.43
    avg=(1.45+1.75*q[:,8].square())*scale
    local=avg*(.92+.86*q[:,9])
    offset=(q[:,10]-.5)*.96
    lateral=(q[:,11]-.5)*.34
    curve=(q[:,12]-.5)*.26
    jitter=.014+.19*q[:,13]**2
    deflection=(.15+.85*q[:,14])
    return torch.stack([depth,side,sign,focus,typ.double(),peak,t,avg,local,
                        offset,lateral,curve,jitter,deflection],1)


def evaluate(q,site,values,flat=False,reverse=False):
    d,turn,sg,o,band,f0,t0,a,v,j,slant,curve,noise,z=q.split(1,1)
    x,y,t=site.T
    # Hold posterior parameters fixed. Evaluate the two target times
    # at -2 and -1 about the most recent observation at zero.
    if reverse:t=-t
    h=x*(1.-turn)+y*turn
    b=(y*(1.-turn)+x*turn)*sg
    d0=(d.square()+o.square()).sqrt()
    r=((d+b).square()+(h-o).square()).sqrt()
    anchor=d0/a+1./(.042*f0)-t0+j
    # Effective travel-time slope and its first curvature term. Removing
    # the curvature changes the path at off-axis locations as well.
    ray=((r-d0)*(1.-.42*(v/a-1.)*b/d)+slant*h+curve*h*b/d)/v
    if flat:ray=(b-o*h/d+slant*h)/v
    gain=(b+d)/r*(d0/r).sqrt()
    speed=v.new_tensor([.725,.95,1.26,1.85])
    which=(band*5.+(v>speed).sum(1,keepdim=True)).long()
    def filter(tau):
        t=(tau*RES+HALF).clamp(0.,2.*HALF-1.)
        k=t.long()
        alpha=t-k
        return (values[which,k]*(1.-alpha[:,:,None])+values[which,k+1]*alpha[:,:,None]).transpose(1,2)
    p=filter(anchor+ray-t)
    alt=filter(anchor-ray-t)
    # Weak counter-propagating quadrature with shared band and clock.
    return torch.cat([gain[:,None]*p,(.16*z)[:,None]*alt],1)


def init(mode,n,device,flat=False):
    q=parameters(n,device)
    values=table(device)
    site=grid(mode,device)
    t=[]
    for v in q.split(2048):
        a=evaluate(v,site,values,flat)
        b=evaluate(v,site,values,flat,True)
        x=a[:,:,:75]
        h=x-x.mean(2,keepdim=True)
        noise=v[:,12:13].square()
        gram=h@h.transpose(1,2)+torch.eye(4,device=device)[None]*noise[:,:,None]
        chol=torch.linalg.cholesky(gram)
        u=torch.linalg.solve_triangular(chol,torch.eye(4,device=device,dtype=chol.dtype).expand_as(chol),upper=False)
        m=u@h
        out=u@(a[:,:,75:91]-a[:,:,91:])
        other=u@(b[:,:,75:91]-b[:,:,91:])
        ld=2.*chol.diagonal(dim1=1,dim2=2).log().sum(1)-4.*noise[:,0].log()
        t.append((m,out,other,ld))
    m,out,other,ld=[torch.cat(k)for k in zip(*t)]
    return m.flatten(0,1).T.contiguous(),out,other,ld,q
