"""Estimate interior reach by integrating over unknown transport laws.

Each law has its own signed translation, anisotropic coherence lengths,
decorrelation time, diffusivity and unresolved scalar noise. Under a
stationary linear advection-diffusion model with Gaussian spatial spectrum
the lag covariance is the Gaussian heat convolution at a translated
point. A smooth temporal envelope accounts for unobserved motion. We
fit either a scalar or its increments. The inner measurement row is
excluded from a second conditioning problem to check continuation.
"""
import math
import torch
import numpy as np
from inverse29.physics import geometry


def rows(mode):
    c=geometry(mode).astype(int)
    ix={tuple(v):i for i,v in enumerate(c)}
    pairs=[(i,ix[a,b,t-1])for i,(a,b,t) in enumerate(c)if (a,b,t-1) in ix]
    up,down=np.asarray(pairs).T
    assert len(up)==71 and np.array_equal(up[-16:],np.arange(75,91))
    assert np.array_equal(down[-16:],np.arange(91,107))
    location=c[up]
    held=np.where(np.isin(location[:55,1],[4,15]))[0]
    assert len(held)==26
    keep=np.setdiff1d(np.arange(55),held)
    return c,up,down,held,keep


def factor(k,n):
    # Conditional scalar mean and the model evidence with a common
    # Jeffreys prior on the unknown gain of the local field.
    l=torch.linalg.cholesky(k[:,:n,:n])
    logdet=l.diagonal(dim1=1,dim2=2).log().sum(-1)*2.
    inv=torch.cholesky_inverse(l)
    route=inv@k[:,:n,n:]
    latent=(k[:,n:,n:].diagonal(dim1=1,dim2=2)-
            (route*k[:,:n,n:]).sum(1)).clamp_min(0.)
    base=k[:,n:,n:].diagonal(dim1=1,dim2=2).clamp_min(1.e-18)
    reach=(1.-latent/base).mean(1)
    return inv,route,logdet,reach


def pack(rows):
    q,r,d,a=[torch.cat(v)for v in zip(*rows)]
    return q.flatten(0,1).T.contiguous(),r.transpose(1,2).flatten(0,1).T.contiguous(),d,a


def init(mode,device,n=768):
    c,u,d,held,keep=rows(mode)
    f=lambda q:torch.as_tensor(q,device=device,dtype=torch.double)
    j=lambda q:torch.as_tensor(q,device=device,dtype=torch.long)
    coords=f(c)
    rel=coords[:,None]-coords[None]
    full,short=[],[]
    orient=torch.quasirandom.SobolEngine(9,scramble=True,seed=3111395).draw(n,dtype=torch.double)
    act=orient.to(device)
    angle=2.*math.pi*act[:,0]
    speed=(-3.4+4.66*act[:,1]).exp()
    h=(-.24+2.95*act[:,2]).exp()
    w=h*(-1.14+2.28*act[:,3]).exp()
    diffusion=(-7.3+7.4*act[:,4]).exp()
    decay=(-.46+4.2*act[:,5]).exp()
    noise=(-7.2+5.85*act[:,6]).exp()
    vx=speed*angle.cos()
    vy=speed*angle.sin()
    # A vertical or horizontal motion with little drift of the other
    # coordinate is also plausible in the presence of shear.
    vx=torch.where(act[:,7]<.23,vx*.08,vx)
    vy=torch.where(act[:,7]>.77,vy*.08,vy)
    inc=act[:,8]<.42
    delta=f(np.eye(107)[u]-np.eye(107)[d])
    obs=j(np.r_[keep,held])
    x,y,t=rel.unbind(-1)
    eye=torch.eye(len(coords),device=device,dtype=torch.double)
    for j0 in range(0,n,64):
        a,b,p,q,k,tau,e,m=[v[j0:j0+64,None,None]for v in (vx,vy,h,w,diffusion,decay,noise,inc)]
        X=p.square()+2.*k*t.abs()
        Y=q.square()+2.*k*t.abs()
        law=-.5*((x-a*t).square()/X+(y-b*t).square()/Y+(t/tau).square())
        kernel=(law.exp()*(p*q)/(X*Y).sqrt())+e.square()*eye
        change=delta@kernel@delta.T
        tendency=kernel.index_select(1,j(u)).index_select(2,j(u))
        cov=torch.where(m,tendency,change)
        full.append(factor(cov,55))
        short.append(factor(cov.index_select(1,obs).index_select(2,obs),len(keep)))
    params=torch.stack([vx,vy,h.log(),w.log(),decay.log(),diffusion.log(),inc.double()],1)
    return (j(u[:55]),j(d[:55]),j(held),j(keep),params,pack(full),pack(short))


def mixture(v,bank):
    q,r,d,a=bank
    n=len(v)
    gram=((v@q).view(n,-1,q.size(0))*v[:,None]).sum(2).clamp_min(1.e-36)
    score=-.5*(d+v.size(1)*gram.log())
    w=(score*.59).softmax(1)
    p=(v@r).view(n,len(d),-1)
    out=(w[:,None]@p)[:,0]
    strength=w@a[:,None]
    power=p.square().mean(2)
    confidence=out.square().mean(1,keepdim=True)/(1.e-25+(power*w).sum(1,keepdim=True))
    return out,w,strength,confidence


def forecast(x,bank):
    u,d,held,keep,params,full,short=bank
    v=x.double().index_select(1,u)-x.double().index_select(1,d)
    p,w,r,c=mixture(v,full)
    b,_,s,f=mixture(v.index_select(1,keep),short)
    check=v.index_select(1,held)
    def norm(a):
        return a.square().mean(1,keepdim=True).clamp_min(1.e-36).sqrt()
    cos=((b/norm(b))*(check/norm(check))).mean(1,keepdim=True)
    gain=1.-norm(b-check)/norm(check)
    velocity=params[:,:2]
    mean=w@velocity
    avg=w@velocity.norm(dim=1,keepdim=True)
    directed=mean.norm(dim=1,keepdim=True)/avg.clamp_min(1.e-12)
    vx,vy=mean.unbind(1)
    speed=torch.stack([vx,vy],1)
    extras=torch.cat((r,c,s,f,cos,gain.clamp(-2.,1.),directed,avg,speed,w@params[:,2:]),1)
    return torch.cat((p,extras),1)


def collect(x,bank,batch=128):
    return torch.cat([forecast(t,bank)for t in x.split(batch)])


if __name__=="__main__":
    from .learn import MODE
    torch.set_num_threads(1)
    torch.manual_seed(315)
    k=init(MODE,"cpu",n=256)
    x=torch.randn(109,75,dtype=torch.double)
    p=collect(x,k)
    assert p.size(1)==31 and torch.isfinite(p).all()
    z=collect(-2.1*x+.5,k,23)
    assert torch.allclose(p[:,:16]*(-2.1),z[:,:16])
    assert torch.allclose(p[:,16:],z[:,16:])
    print("reach",p.shape,float(p[:,16].mean()))
