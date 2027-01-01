"""H248. Condition only on measured projections of the space-time state.

The empirical lag operator is built by translating an observed movie
and averaging its outer products. Padded shifts are contractions even
under large accelerations. The Schur complement is kept in the hidden
space, including the part missed by the entire historical aperture.
"""
from functools import lru_cache
import math
import torch,numpy as np
from . import cross243 as w
from .design80 import rms,ctr
D=torch.double
LAGS=(1,2,3,4,5,6,7)
REGIMES=("Forward","Reverse","Frozen","State")
NAMES=("Late","PRESS","Memory","Posterior","Minimum","Average","Median","Directed","LateOnly","Null")
MODES=tuple(f"{k}{i}"for k in REGIMES for i in LAGS)+NAMES
TAG=("cv","nll","age","state","pilot","energy","radius","variance","gain","history","surprise","lag",
     "ratio","lost","left","total")+tuple("sd"+str(j)for j in range(15))+tuple("res"+str(j)for j in range(15))


@lru_cache(None)
def dct(dev):
    k=torch.arange(4,device=dev,dtype=D)
    f=torch.cos(torch.pi/4.*(k[None]+.5)*k[:,None])/math.sqrt(2.)
    f[0]*=.5**.5
    z=torch.kron(f.contiguous(),f.contiguous())[1:]
    torch.testing.assert_close(z@z.T,torch.eye(15,device=dev,dtype=D))
    return z


@lru_cache(None)
def layout(dev,n):
    geo=w.details(dev,n)
    ix=geo[4]
    col=torch.cat([torch.arange(33,device=dev),torch.arange(33,device=dev),
                    torch.arange(9,device=dev),torch.arange(33,49,device=dev)])+388
    rows=ix[col,:388]
    ids=geo[12]
    index=ids[:,None]*n*n+rows
    return geo,index


def construct(h,n):
    geo,index=layout(h.device,n)
    u=h[:,geo[0]].double()
    d=u.diff(dim=1)
    # Reconstruct the conditional first moments of each frame. The
    # remaining energy contributes nonpropagating conditional variance.
    a,p,xf,_,_,nu=w.project(u,n,geo,5)
    b,r,yf,_,_,nv=w.project(d,n,geo,5)
    z=torch.stack((a[:,1:-1],b[:,1:],b[:,:-1]),2)
    power=(z[:,:,:,None]*z[:,:,None,:].conj()).mean(1)
    row=torch.arange(3,device=h.device)
    prior=torch.stack([p,r,r],1)
    rest=torch.stack([1.-xf,1.-yf,1.-yf],1)
    power[:,row,row]+=rest*prior
    c=.84*power
    c[:,row,row]+=.16*prior
    total=c[:,row,row].real.sum((-1,-2)).clamp_min(1.e-12).sqrt()
    z=z/total[:,None,:,None,None]
    c=c/(total[:,:,None,None,None]*total[:,None,:,None,None])
    inv=lambda v:torch.fft.ifft2(v,norm="forward").real.flatten(1)
    def state(j):
        gram=inv(c[:,j,j])[:,geo[4][:388,:388]]
        noise=(nu if j==0 else nv)*2.+5.e-8
        gram=.5*(gram+gram.mT)+torch.diag_embed(noise[:,None].expand(-1,388))
        Q,ic=w.spec.factor(gram)
        y=u[:,-1] if j==0 else d[:,-1]
        y=y/w.fault(y)[:,None]
        basis=Q@y.unsqueeze(-1)
        return Q,basis
    late=inv(c)[:,geo[9]]
    late=(late+late.mT)*.5
    std=torch.stack((w.fault(u[:,1:-1]),w.fault(d[:,1:]),w.fault(d[:,:-1])),1)
    base=std[:,:,-4:].log().mean(-1).exp()
    amp=torch.stack([nu,nv,nv],1)
    return z,c,late,state(0),state(1),base,amp


def project(C):
    D0=dct(C.device)
    A=D0@C[:,75:,75:]@D0.T
    return A.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-14)


def posterior(C,loc,geo,prior,values,scale,noise,lag,coherence):
    # C and loc are prior conditional on history. Profile all three
    # late constants under the residual model, integrating a common scale.
    idx=geo[12]
    Y=values/scale[:,:,idx[:75]]-loc[:,None,:75]
    B,g,r,p,risk,nll,e,M=w.solve_system(C,Y,noise,geo)
    raw=(B+loc[:,None,75:])*scale[:,:,1,None]
    K=C[:,:75,:75]+torch.diag_embed(noise[:,idx[:75]])
    cross=C[:,75:,:75]
    post=C[:,75:,75:]-M@cross.mT-cross@M.mT+M@K@M.mT
    D0=dct(values.device)
    v=(D0@post@D0.T).diagonal(dim1=-2,dim2=-1)
    before=project(C)
    after=v.clamp_min(1.e-15)
    rem=after/prior
    lost=before/prior
    obs=w.fault(values[:,:,33:66])
    ratio=scale[:,:,1]/obs
    rep=lambda a:a[:,None].expand_as(e)
    norm=torch.linalg.vector_norm(M,dim=(1,2))
    energy=rms(ctr(raw))/obs
    diag=torch.stack([g*ratio,nll,torch.ones_like(e)*lag,r,p,energy,risk*ratio,rep(after.mean(1)),
            rep(norm),rep(coherence),e,rep(w.fault(loc[:,75:])),ratio,rep(lost.mean(1)),
            rep(rem.mean(1)),rep(prior.mean(1))],-1)
    sig=(after[:,None]*e[:,:,None]).sqrt()*ratio[:,:,None]
    f=torch.cat([diag,sig,rem[:,None].expand_as(sig)],-1)
    return raw,f


def unroll(h,q,n):
    geo,index=layout(h.device,n)
    z,c,late,S,L,base,nug=construct(h,n)
    oi,oj=geo[1:3]
    a=q[...,oi].double()
    delta=q[...,oj].double()-a
    back=a[:,:,:9]-q[:,:,:9].double()
    packet=torch.cat((a,delta,back),2)
    scale=(base[:,None]*torch.stack([w.fault(v)for v in (a,delta,back)],-1)).sqrt()
    noise=nug*3.+1.e-7
    origin=project(late)
    rep=h.new_zeros(len(h),91,dtype=D)
    def calc(cov,mu,tau,coh):
        return posterior(cov,mu,geo,origin,packet,scale,noise,tau,coh)
    init=calc(late,rep,0.,rep[:,0])
    # Cross-covariance uses the same frame pairs for every late channel.
    # Padded shift and its transpose both have spectral norm at most one.
    rot=[]
    for kind in REGIMES:
        idx=0 if kind=="State"else 1
        Q,b=S if idx==0 else L
        for lag in LAGS:
            if kind=="Frozen":support=.84*(.985**lag)*(z*z[:,:,idx,None].conj()).mean(1)
            elif kind=="State"and lag==1:support=.84*(z*z[:,:,0,None].conj()).mean(1)
            else:
                offset=lag-int(kind=="State")
                left,right=z[:,offset:],z[:,:-offset]
                if kind=="Reverse":left,right=right,left
                support=.84*(left*right[:,:,idx,None].conj()).sum(1)/8.
            cross=torch.fft.ifft2(support,norm="forward").real.flatten(1)[:,index]
            cond=late-(cross@Q)@cross.mT
            cond=.5*(cond+cond.mT)
            mean=(cross@b).squeeze(-1)
            corr=support[:,idx].real.sum((-1,-2))
            rot.append(calc(cond,mean,lag,corr))
    a,b=map(lambda z:torch.stack(z,2),zip(*rot))
    # The current-increment baseline and the reset control cost
    # the same as every other readout once the bank has been formed.
    mask=(geo[12][:,None]==geo[12][None,:]).double()
    static=calc(late*mask,rep,0.,rep[:,0])
    join=lambda x:torch.cat((x[0],x[1][:,:,None]),2)
    v=join((a,init[0]))
    g=join((b,init[1]))
    nll=g[...,1]+.025*g[...,6].clamp_max(10.)
    q1=g[...,0].clamp_min(1.e-7).log()
    def average(cost,amt):
        w=(-amt*cost).softmax(-1)
        return (v*w[...,None]).sum(2),(g*w[...,None]).sum(2)
    def masked(k):
        penalty=torch.ones_like(nll)*50.
        penalty[:,:,k:k+len(LAGS)]=0.
        return average(nll+penalty,16.)
    near=average(nll,20.)
    minimum=average(nll,1.e4)
    cv=average(q1,6.)
    frozen=masked(2*len(LAGS))
    dynamic=masked(0)
    plain=average(nll,0.)
    def median():
        a0,b0=near
        for _ in range(8):
            cost=nll*14.+.5*((rms(ctr(a0[:,:,None]-v))/w.fault(delta)[:,:,None]).square()+g[...,6].square()+1.e-12).log()
            a0,b0=average(cost,1.)
        return a0,b0
    misc=[init,cv,frozen,near,minimum,plain,median(),dynamic,static,(init[0]*0.,init[1])]
    assert len(misc)==len(NAMES)
    x,y=[torch.stack(r,2)for r in zip(*misc)]
    z=torch.cat((a,x),2)
    t=torch.cat((b,y),2)
    assert z.isfinite().all()and t.isfinite().all()and t.size(3)==len(TAG)
    return z,t


@torch.no_grad()
def solve(h,q,n,batch=24):
    parts=[unroll(u,v,n)for u,v in zip(h.split(batch),q.split(batch))]
    return tuple(torch.cat(t)for t in zip(*parts))


def safe(h,q,n,errors,offset=0):
    try:return (*solve(h,q,n),h.new_ones(len(h),dtype=torch.bool))
    except (AssertionError,torch.linalg.LinAlgError)as exc:tag=type(exc).__name__
    if len(h)>1:
        i=len(h)//2
        a=safe(h[:i],q[:i],n,errors,offset)
        b=safe(h[i:],q[i:],n,errors,offset+i)
        return tuple(torch.cat(t)for t in zip(a,b))
    errors.append((offset,tag))
    return h.new_zeros(1,2,len(MODES),16,dtype=D),h.new_zeros(1,2,len(MODES),len(TAG),dtype=D),h.new_zeros(1,dtype=torch.bool)
