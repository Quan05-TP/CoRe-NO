"""H267. Identify propagation from nine *differences* of exterior frames.

Cubic suppression of weak singular responses is an experimental
regularizer. It is not a claim of minimaxity. This model is invariant
to additive static observation offsets, not to unknown PDE forcing.
"""
import math,numpy as np,torch
from functools import lru_cache
from . import phase260 as ph,schur248 as s
from .design80 import ctr,rms
D=torch.double
# Each dictionary acts on every query. No source label is used.
CASES=(("slow",3),("slow",5),("slow",8),("transport",4),("transport",7),
      ("growth",4),("growth",7),("wave",4),("wave",7),("wave",9))
NAMES=("Symbol","Cubic","Ridge","Extrapolate","Taper","Absolute","Natural",
    "NoClock","NoGuard","NoModel","Inverse","Stable","Flight","Decay","Shear","Forced",
    *("One"+name+str(k)for name,k in CASES))
EPS=1.e-10
INFO=("residual","phase","cross","test","likelihood","distance","concentration",
      "confidence","energy","radius","disagreement","time","retained","dispersion","speed",
      "drift","diffuse","growth","wave","dominance","slope","prior","filter","frequencies")


@lru_cache(None)
def setup(dev,k):
    ids,lo,hi,X,B,C,freq,costs,t,future,clock,speeds,left=ph.setup(dev,64,k,.005,False)
    wave=np.array([(x,y)for x in range(0,k+1)for y in range(-k,k+1)
                     if (x>0 or y>0) and x*x+y*y<=k*k])
    xy=torch.as_tensor(wave*2*np.pi/64.,device=dev,dtype=D)
    U=B[lo]-B[lo].mean(0,True)
    V=U[:9]-U[:9].mean(0,True)
    C=C-C.mean(0,True)
    A=X.contiguous()
    # Whiten covariances of first differences of independent sensor noise.
    diff=torch.eye(10,device=dev,dtype=D).diff(dim=0)
    L=torch.linalg.cholesky(diff@diff.T)
    W=torch.linalg.solve_triangular(L,torch.eye(9,device=dev,dtype=D),upper=False)
    return ids,lo,hi,A,U,V,C,xy,freq,costs,t[1:]-6.,future-6.,speeds,left,W


def identify(history,geo):
    ids,lo,hi,X,U,V,C,xy,freq,costs,t,future,speeds,left,W=geo
    # Estimate a local velocity by the weak phase slope, using the
    # Fourier spectrum of differences. A separate isotropic model fits
    # a growth, Laplacian and bilaplacian decay rate on the same input.
    c=history@left.T
    mid=.5*(c[:,1:]+c[:,:-1])
    d=c.diff(dim=1)
    co,si=mid.chunk(2,-1)
    ene=(co.square()+si.square()).sum(1)
    den=ene+.1*ene.mean(1,True)+EPS
    wt=ene/den
    dx,dy=d.chunk(2,-1)
    slip=((dx*si-dy*co).sum(1)/den)
    mul=((dx*co+dy*si).sum(1)/den)
    def fit(X,y,l2):
        gram=X.T@(wt[:,:,None]*X)
        M=gram+torch.diag(gram.new_tensor(l2))
        return torch.linalg.solve(M,((wt*y)@X).unsqueeze(-1)).squeeze(-1)
    vel=fit(xy,slip,[.014,.014]).clamp(-1.6,1.6)
    ks=xy.square().sum(1)
    gain=fit(torch.stack((torch.ones_like(ks),ks*4.,(ks*4.)**2),-1),mul,[.007,.01,.04])
    g=(gain@torch.stack((torch.ones_like(ks),ks*4.,(ks*4.)**2))).clamp(-.35,.23)
    v=c[:,1:-1]
    energy=v.square().sum(1)
    accel=(v*(c[:,2:]+c[:,:-2]-2.*v)).sum(1)
    trial=2.*((speeds[:,None]*freq).cos()-1.)
    score=((accel[:,None]-trial*energy[:,None]).square()/(energy+.02*energy.mean(1,True)+EPS)[:,None]).sum(-1)
    wave=speeds[score.argmin(1)]
    return vel,g,wave


def fit(h,q,mode,k):
    geo=setup(h.device,k)
    ids,lo,hi,X,U,V,C,xy,freq,costs,t,future,speeds,left,W=geo
    Y=ctr(h[:,ids].double().diff(dim=1))
    scale=rms(Y.flatten(1)).clamp_min(1.e-10)
    Y=Y/scale[:,None,None]
    Q=ctr(q[...,hi].double()-q[...,lo].double())/scale[:,None,None]
    back=ctr(q[...,lo[:9]].double()-q[...,:9].double())/scale[:,None,None]
    amp=rms(Q).clamp_min(.00002)
    vel,g,speed=identify(Y,geo)
    B=len(h)
    zero=Y.new_zeros((B,len(freq)))
    if mode=="transport":
        phase=(vel@xy.T).repeat(1,2)
        # cos(x+a), sin(x+a) = [cos(x),sin(x)] cos(a) + [-sin(x),cos(x)] sin(a).
        def extra(x):
            u,v=x.chunk(2,1)
            return torch.cat((-v,u),1)
        def blocks(x):return torch.cat([x,extra(x)],1)
        group=2
    elif mode=="wave":
        phase=speed[:,None]*freq[None]
        def blocks(x):return torch.cat([x,x],1)
        group=1
    else:
        phase=zero
        def blocks(x):return x
        group=1
    growth=g.repeat(1,2)if mode in ("growth","transport")else zero
    def design(t):
        phi=phase[:,None]*t[:,None]
        amp=(growth[:,None]*t[:,None]).exp()
        if mode in ("slow","growth"):return amp
        return torch.cat((amp*phi.cos(),amp*phi.sin()),2)
    Z=blocks(X)
    def matrix(x,t):
        a=blocks(x)*design(t)[:,:,None]
        if group==2:a=sum(a.chunk(2,3))
        return a
    def fold(x):
        if group==1:return x
        return sum(x.chunk(2,2))
    # Profile spatial amplitudes. Whiten only the history. Late evidence
    # uses the same centers but an independent misspecification penalty.
    T=W@design(t)
    G=fold(fold((Z.T@Z)*(T.mT@T)).mT)
    b=fold((((W@Y)@Z)*T).sum(1,True)).mT
    c=costs.repeat(2)if mode=="wave"else costs
    H=G+torch.diag(.03*c.square())
    L=torch.linalg.cholesky(H)
    prior=torch.cholesky_solve(b,L)
    forward=prior.mT.repeat(1,1,group)
    residual=Y-(forward*design(t))@Z.T
    hist=rms(residual.flatten(1))
    last=rms(residual[:,-2:].flatten(1))
    query=torch.cat((Q,.77*back),2)
    A=torch.cat([matrix(U,future),.77*matrix(V,future-1.)],2)
    yhat=(A@prior[:,None]).squeeze(3)
    dev=query[:,:,None]-yhat[:,None]
    cost=rms(dev)/(.04+amp[:,:,None])
    # Profile the common age on current measured differences.
    jj=cost.argmin(-1)
    bi=torch.arange(B,device=h.device)[:,None]
    ii=torch.arange(2,device=h.device)[None]
    A0=A[bi,jj]
    loss=cost.amin(-1)
    dist=cost.sort(-1).values
    cut=dist[:,:,1]-loss
    J=matrix(C,future)[bi,jj]
    P=A0.mT@A0
    rhs=A0.mT@query.unsqueeze(-1)
    # tau=4*lambda, effective reduction factor s^2/(s^2+tau).
    # Differentiate the empirical ridge from the static misspecification model.
    slope=.003+(.55*hist**2+.13*last**2)[:,None]+.09*loss.square().clamp_max(36.)
    lam=(.002+1.3*slope[...,None]*c.square()).clamp(1.e-5,30.)
    # Same target at both ridge levels. Column scaling implements the
    # filter with SVD of H_obs times diag(lam)^(-1/2).
    mat=G[:,None]+12.*P
    right=b[:,None]+12.*rhs
    def solve(scale):
        L=torch.linalg.cholesky(mat+torch.diag_embed(scale*lam))
        return torch.cholesky_solve(right,L),L
    z,L1=solve(1.)
    w,L4=solve(4.)
    rg=(J@z).squeeze(-1)
    cubic=(J@((4.*w-z)/3.)).squeeze(-1)
    base=(J@prior[:,None]).squeeze(-1)
    # chi ~ sqrt of unexplained target prior energy, averaged for the
    # actual spatial target. No complement-space directions discarded.
    post=torch.cholesky_solve(J.mT,L1)
    energy=J.square()/lam[:,:,None]
    rel=(post*J.mT).sum((2,3))/energy.sum((2,3)).clamp_min(EPS)
    retained=(1.-rel).clamp(0.,1.)
    conf=1./(1.+(loss/.67).pow(3.)+(hist[:,None]/.22).square())
    mag=rms(rg)/amp
    def cap(z):return z*(1.65*amp/rms(z).clamp_min(EPS)).clamp_max(1.)[...,None]
    gain=(1./(1.+(hist[:,None]/.16).square()+(loss/.54).square())).clamp(0.,1.)
    a0=lambda x:x[:,None].expand_as(amp)
    y=torch.stack([cap(cubic),cap(rg),cap(base),cubic,rg,cap((J@w).squeeze(-1))],2)
    feat=torch.stack([a0(hist),cut,a0(last),loss,torch.log(.0001+loss),dist.mean(2),cost.std(2),
        conf,mag,rel, rms(cubic-rg)/amp,11.+jj,retained,rms(base-rg)/amp,a0(speed),
        a0(vel.norm(dim=1)),a0(g.mean(1)),a0(g.abs().amax(1)),a0(hist*0.+float(mode=="wave")),
        gain,slope,lam.mean(2),rms(cubic)/amp,a0(hist*0.+k)],-1)
    return y*scale[:,None,None,None],feat


def block(h,q):
    a,b=zip(*(fit(h,q,*spec)for spec in CASES))
    vals,infos=torch.stack(a,2),torch.stack(b,2)
    h0=infos[...,0]
    q0=infos[...,3]
    score=(.003+h0+.70*q0+.12*infos[...,2]).log()
    weight=(-5.*score).softmax(2)
    def avg(y):return (weight[...,None]*y).sum(2)
    info=avg(infos)
    c,r,raw,open_c,open_r,strong=vals.unbind(3)
    conf=infos[...,7:8]
    gate=infos[...,19:20]
    def masked(i,j):return (c[:,:,i:j]*gate[:,:,i:j]*(-5.*score[:,:,i:j]).softmax(2)[...,None]).sum(2)
    methods=[avg(c*conf),avg(c),avg(r),avg(raw),avg(c*gate),avg(open_c),avg(r*conf),
       ((-.5-5.*(.03+h0).log()).softmax(2)[...,None]*c*conf).sum(2),
       avg(c*infos[...,12:13]),(c*gate).mean(2),avg(open_r),avg(strong*conf),
       masked(7,10),masked(5,7),masked(3,5),masked(0,3),*(c*conf).unbind(2)]
    assert len(methods)==len(NAMES)
    return torch.stack(methods,2),info


def solve(h,q):
    def fixed(x,y):
        num=len(x)
        ids=torch.arange(16,device=x.device).clamp_max(num-1)
        return tuple(v[:num]for v in block(x[ids],y[ids]))
    return tuple(torch.cat(v)for v in zip(*[fixed(x,y)for x,y in zip(h.split(16),q.split(16))]))
