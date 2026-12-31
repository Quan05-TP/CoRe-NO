"""Angularly gated Bessel continuation and conservative exterior refitting.

Based on a second text-only Carbon High suggestion after H144. All folds
recompute their own scales, weights and coefficients. Our default compares
the proposed map with the best scalar option, including identity.
"""
import torch,numpy as np
from functools import lru_cache
from scipy.special import j0,j1
from . import shell75 as shell,layout74 as geom
from .design80 import ctr

LOBES=(1.4,3.3,5.2)
LAMBDA=(.001,.01,.1,.5,2.)
NAMES=("Bessel","Original","Scalar","NoSignCheck","Always","AlwaysScalar",
       "Perpendicular","NoWave","NoAcceleration","NoDrift","Prior","BestScalarGate")
INFO=("base","scalar","joint","aligned","active","requested","lambda","accel",
      "wave","drift","displacement","normal","evidence","proxyGain")
EPS=1.e-30


def norm(x):return torch.linalg.vector_norm(x,dim=-1)


@lru_cache(None)
def geometry(g,device):
    p=np.array(geom.CORE)+.5
    s=shell.sensor(g,0)[0]+.5
    theta=np.arctan2(s[:,1],s[:,0])
    order=np.argsort(theta)
    dt=np.diff(np.r_[theta[order],theta[order][0]+2*np.pi])
    w=np.zeros(33)
    w[order]=(dt+np.roll(dt,1))/2.
    assert np.all(w>0.) and abs(w.sum()-2*np.pi)<1.e-11
    u=np.c_[np.ones(33),s]
    mean=np.eye(33)-w[None]/w.sum()
    affine=np.eye(33)-u@np.linalg.solve(u.T*w@u,u.T*w)
    m=np.arange(1.,9.)
    f=np.c_[np.cos(theta[:,None]*m),np.sin(theta[:,None]*m)]
    c=np.linalg.solve(f.T*w@f+1.e-4*np.eye(16),f.T*w)
    d=p[:,None,:]-s[None,:,:]
    h=np.linalg.norm(d,axis=2)
    r=np.linalg.norm(s[:,None]-s[None],axis=2)
    a,b=[],[]
    t=np.eye(16)-1./16.
    # Keep the original 14 scaling at the far gap and the analogous
    # nominal distance at gap four. The arrays are not circles.
    for z in LOBES:
        k=z/g
        K=j0(k*r)+.01*np.eye(33)
        a.append(t@j0(k*h)@np.linalg.solve(K,mean))
        b.append([t@(-k*j1(k*h)*d[...,j]/h)@np.linalg.solve(K,affine)for j in range(2)])
    k=2./g
    q=t@j0(k*h[:,:9])@np.linalg.solve(j0(k*r[:9,:9])+.01*np.eye(9),np.eye(9)-1./9.)
    assert np.max(abs(np.array(b)@u))<1.e-9
    assert np.max(abs(np.array(a).sum(-1)))<1.e-9
    assert np.max(abs(q.sum(1)))<1.e-9
    return tuple(torch.as_tensor(x,dtype=torch.double,device=device)
                 for x in (c@mean,c@affine,np.tile(m*m,2),np.array(a),np.array(b),q))


def fields(x,g):
    c,u,m,a,b,t=geometry(g,x.device)
    _,hi,lo=shell.sensor(g,0)
    v=x[...,hi].double()
    w=x[...,lo].double()
    d=ctr(v-w)
    y=ctr(.5*(v+w))
    alpha=ctr(v[...,:9]-2.*w[...,:9]+x[...,:9].double())
    def gate(f):
        # Scale-free angular roughness. No claim that this estimates
        # wavenumber consistently on a finite irregular sampling array.
        z=(2.*(f.square()*m).sum(-1)/f.square().sum(-1).clamp_min(1.e-100)).sqrt()
        return (-((z[...,None]-z.new_tensor(LOBES))**2)/2.42).softmax(-1)
    band=gate(d@c.T)
    smooth=gate(y@u.T)
    wave=torch.einsum("btn,lin->btli",d,a)*band[...,None]
    memory=alpha@t.T
    motion=torch.einsum("btn,ldin,btl->btdi",y,b,smooth)
    return ctr(torch.cat((wave,memory[:,:,None],motion),2))


def folds(device):
    z=torch.arange(20,device=device)
    k=(z[:,None]//5!=z[None,:]//5)&(z[:,None]%5!=z[None,:]%5)
    m=torch.cat((k.new_ones((1,20)),k)).double()
    assert (m[1:].sum(1)==12).all()
    return m/m.sum(1,True)


def fit(phi,y,iterations=15):
    # Store Gram and X^T residual once. Each update solves for the
    # increment from the fixed identity prior, not the previous iterate.
    n,t,d,_=phi.shape
    assert t==20 and y.shape==(n,20,16)
    r=y-phi[:,:,0]
    G=(phi@phi.transpose(-2,-1)).flatten(2)
    C=(phi@r.unsqueeze(-1)).squeeze(-1)
    A=r.square().sum(-1)
    W=folds(phi.device)
    diag=W@phi.square().sum(3)
    valid=diag[...,:1].sqrt()>EPS
    # A zero prior gives a singular prior metric. Such folds abstain.
    s=diag.sqrt().clamp_min(EPS)
    scale=s[:,:,:1]
    # Derive the normal equations in native units then divide by
    # column norms. Shapes are history, fold, lambda, channel.
    lam=y.new_tensor(LAMBDA)
    alpha=y.new_zeros((n,21,len(lam),d))
    eye=torch.eye(d,device=y.device,dtype=y.dtype)
    for _ in range(iterations):
        flat=alpha.flatten(1,2)
        gg=(flat[:,:,:,None]*flat[:,:,None,:]).flatten(2)
        rr=A[:,None,:]-2.*(flat@C.transpose(1,2))+gg@G.transpose(1,2)
        rr=rr.unflatten(1,(21,len(lam)))
        w=W[None,:,None,:]*scale[:,:,None]/(rr.clamp_min(0.)+1.e-6*scale[:,:,None].square()).sqrt()
        wt=w.flatten(1,2)
        left=(wt@G).reshape(n,21,len(lam),d,d)/s[:,:,None,:,None]/s[:,:,None,None,:]
        right=(wt@C).reshape(n,21,len(lam),d)/s[:,:,None,:]
        left=left+lam[:,None,None]*eye
        if d==1:z=right/left[...,0]
        else:z=torch.linalg.solve_ex(left,right.unsqueeze(-1))[0].squeeze(-1)
        alpha=torch.where(valid[:,:,None],z/s[:,:,None],0.)
    assert torch.isfinite(alpha).all()
    return alpha


def apply(phi,v):
    return torch.einsum("btkd,btlk->btld",phi,v)


def orth(u,v):
    return u-((u*v).sum(-1,True)/v.square().sum(-1,True).clamp_min(EPS**2))*v


def one(h,q,g,prior):
    x,y=geom.gather(h,g)
    f=fields(torch.cat((x[:,:,0],q),1),g)
    y=ctr(y)
    base=ctr(prior.double())
    phi=torch.cat((base[:,:,None],f),2)
    a=phi[:,:20]
    b=phi[:,20:]
    r=y-a[:,:,0]
    joint=fit(a,y)
    amp=fit(a[:,:,:1],y)
    clip=apply(a,joint[:,1:])
    value=apply(a[:,:,:1],amp[:,1:])
    off=r[:,:,None]-value
    perp=orth(clip,a[:,:,:1])
    proj=(off*perp).sum(-1)/norm(off).clamp_min(EPS)
    signed=proj.unflatten(1,(4,5)).mean(1)
    vote=(signed>0.).sum(1)
    e0=norm(r).sum(1)
    e1=norm(off).sum(1)
    e7=norm(r[:,:,None]-clip).sum(1)
    best1,k1=e1.min(1)
    pick1=best1<e0
    scalar=e0.minimum(best1)
    direct=(vote>=4)
    ref=(e1-e7).masked_fill(~direct,-torch.inf)
    gain,k=ref.max(1)
    good,k7=(scalar[:,None]-e7).masked_fill(~direct,-torch.inf).max(1)
    best7,k0=e7.min(1)
    n=torch.arange(len(h),device=h.device)
    def view(u):return u[:,None,None]
    raw=b[:,:,0]
    simple=raw*(1.+view(amp[n,0,k1,0]))
    scalar_pred=torch.where(view(pick1),simple,raw)
    comp=b*joint[n,0,k7][:,None,:,None]
    def project(index):return raw+(b*joint[n,0,index][:,None,:,None]).sum(2)
    joined=project(k7)
    original=project(k)
    best=project(k0)
    def fallback(p):return torch.where(view(good>0.),p,scalar_pred)
    ans=fallback(joined)
    old=torch.where(view(gain>0.),original,scalar_pred)
    extra=orth(joined,raw)
    pred=[ans,old,scalar_pred,torch.where(view(best7<scalar),best,scalar_pred),
          best,simple,fallback(scalar_pred+extra),
          fallback(joined-comp[:,:,1:4].sum(2)),fallback(joined-comp[:,:,4]),
          fallback(joined-comp[:,:,5:].sum(2)),raw,
          torch.where(view((gain>0.)&(e7[n,k]<scalar)),original,scalar_pred)]
    pop=norm(y).sum(1).clamp_min(EPS)
    ix=torch.where(torch.isfinite(good),k7,k0)
    U=norm(raw).sum(1).clamp_min(EPS)
    def energy(x):return norm(x).sum(1)/U
    stats=torch.stack((e0/pop,scalar/pop,best7/pop,vote[n,ix],(good>0.).double(),
               (gain>0.).double(),y.new_tensor(LAMBDA)[ix],energy(comp[:,:,4]),
               energy(comp[:,:,1:4].sum(2)),energy(comp[:,:,5:].sum(2)),
               energy(ans-raw),energy(orth(ans,raw)),(scalar-e7[n,ix])/pop,
               (e0-torch.where(good>0.,e7[n,k7],scalar))/pop),-1)
    assert len(pred)==len(NAMES)and stats.size(1)==len(INFO)
    return ctr(torch.stack(pred,2)),stats


def core(h,q,g,prior,batch=24):
    data=[one(a,b,g,c)for a,b,c in zip(h.split(batch),q.split(batch),prior.split(batch))]
    out,info=map(torch.cat,zip(*data))
    assert out.isfinite().all()and info.isfinite().all()
    return out,info
