"""Exterior increments induced by a hidden solenoidal displacement.

For scalar gradient g and stream function psi, advection by its
rotated gradient gives a directional derivative of psi. In particular
the response can alternate in sign over a *smooth*, stationary
potential. Pair each derivative law with its non-derivative control.
"""
import math
import torch
from inverse29.generators import grid
from . import risk


def positions(device):
    loc=torch.as_tensor(grid(risk.MODE)[:235],dtype=torch.double,device=device)
    j,_,pair,core=risk.geometry(device)
    up,down=pair.unbind(0)
    pos=loc.index_select(0,up)
    assert len(up)==55 and (pos[:,:2]==loc[down,:2]).all()
    assert (pos[:,2]-loc[down,2]==1).all()
    return torch.cat((pos,loc[75:235].index_select(0,core))),up,down


def factor(c):
    l=torch.linalg.cholesky(c[:,:55,:55])
    inv=torch.cholesky_inverse(l)
    a=c[:,:55,55:]
    m=inv@a
    frac=(m*a).sum(1).mean(1).clamp(0.,1.)
    det=2.*l.diagonal(dim1=1,dim2=2).log().sum(1)
    return inv,m,det,frac


def build(n=512,device="cpu",seed=368255,chunk=96):
    pos,i,j=positions(device)
    s=torch.quasirandom.SobolEngine(10,scramble=True,seed=seed)
    params=s.draw(n,dtype=torch.double).to(device)
    eye=torch.eye(71,dtype=torch.double,device=device)
    dx,dy,t=(pos[:,None]-pos[None]).unbind(-1)
    groups=[]
    for block in params.split(chunk):
        u=block[:,:,None,None]
        angle=2.*math.pi*u[:,0]
        speed=(-4.2+5.5*u[:,1]).exp()
        vx=speed*angle.cos()
        vy=speed*angle.sin()
        ax=(-.7+3.75*u[:,2]).exp()
        ay=(-.7+3.75*u[:,3]).exp()
        tau=(-.56+4.88*u[:,4]).exp()
        noise=(-7.5+6.6*u[:,5]).exp()
        amp=.65+.35*u[:,6]
        theta=torch.where(u[:,7]<.45,0.,torch.where(u[:,7]<.9,math.pi/2.,u[:,8]*math.pi))
        # Orientation of grad-perp relative to the covariance axes.
        hx=theta.cos()/ax
        hy=theta.sin()/ay
        r=(hx.square()+hy.square()).rsqrt()
        def kernel(time):
            x=(dx-vx*time)/ax
            y=(dy-vy*time)/ay
            cov=(-.5*(x.square()+y.square()+(time/tau).square())).exp()
            d=(x*hx+y*hy)*r
            return torch.stack((cov,cov*(1.-amp*d.square())),0)
        base=kernel(t)
        # Either model increments as a field or difference a transported
        # scalar. Both versions are positive semidefinite by construction.
        cov=torch.where(u[:,9]<.5,base,2.*base-kernel(t-1.)-kernel(t+1.))
        cov=cov/cov[:,:,0:1,0:1]+eye*noise.square()
        groups.append(factor(cov.flatten(0,1)))
    inv,m,det,frac=(torch.cat([v.unflatten(0,(2,-1))for v in a],1).flatten(0,1)
                    for a in zip(*groups))
    return (i,j,inv.transpose(0,1).flatten(1).contiguous(),
            m.transpose(0,1).flatten(1).contiguous(),det,frac,params)


def evaluate(x,bank,temp=.55):
    i,j,inv,m,det,frac,params=bank
    a=x.index_select(1,i).double()-x.index_select(1,j).double()
    s=risk.rms(a)
    z=a/s
    k=len(params)
    d=((z@inv).unflatten(-1,(2*k,55))*z[:,None]).sum(-1).clamp_min(1.e-30)
    likelihood=-.5*temp*(det+55.*d.log())
    p=(z@m).unflatten(-1,(2*k,16))
    w=likelihood.softmax(-1)
    headings=likelihood.unflatten(-1,(2,k)).softmax(-1)
    fields=(headings.unsqueeze(-2)@p.unflatten(1,(2,k))).squeeze(-2)
    mean=(w[:,None]@p).squeeze(1)
    local,curl=fields.unbind(1)
    amp=risk.rms(mean)
    disagreement=risk.rms(curl-local)
    spread=(w*p.square().mean(-1)).sum(-1,True)
    coherent=amp.square()/(spread+1.e-18)
    reach=w@frac[:,None]
    q=w[:,k:].sum(-1,True)
    signs=risk.corr(curl,local)
    prob=w.unflatten(-1,(2,k)).sum(1)
    alignment=prob@torch.cos(params[:,7:8]*math.pi)
    info=torch.cat((q,signs,coherent,reach,amp.asinh(),
                    disagreement.asinh(),prob.square().sum(-1,True),alignment),1)
    return mean*s,local*s,curl*s,info


def collect(x,bank,temp=.55,batch=192):
    return tuple(torch.cat(u)for u in zip(*(evaluate(t,bank,temp)for t in x.split(batch))))


def check():
    torch.manual_seed(36336)
    torch.set_num_threads(1)
    z=torch.randn(64,75,dtype=torch.double)
    g=build(128)
    a=collect(z,g)
    b=collect(.67*z+2.,g,batch=15)
    assert all(torch.isfinite(t).all()for t in a)
    for i in range(4):torch.testing.assert_close(a[i]*(.67 if i<3 else 1.),b[i])
    assert collect(z[:3]*0.,g)[0].abs().max()==0.
    print("curl check",a[0].shape)
