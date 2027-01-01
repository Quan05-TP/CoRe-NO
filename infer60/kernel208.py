"""H208. Exterior spectral covariance transport under unknown smoothness.
Fit mixture weights from ten history frames and a single request.
Use the observed temporal increments as a field in their own right.
"""
import numpy as np,torch
from functools import lru_cache
from . import engine197 as e
from .design80 import ctr,rms
from .network80 import keys
D=torch.double
G=14
EPS=1.e-16
VIEW=("Adaptive","History","Current","Likelihood","Joint","Inverse","Loose","Shape","Soft","Laplacian",
      "Direction","Isotropic","Band","Noise","Nearest","Pooled","Closest","Full","Short","Slow","Median",
      "Conservative","Down","Late","Earlier","Flat","Log","Risk","Equal","Diagonal","Aggressive","Sampling")
INFO=("length","exponent","width","noise","energy","confidence","risk","historical","level","analog","kappa","late",
      "innovation","direction","gap","min","coherence","std","change","holdout","amplitude","back","support","transfer")


def templates():
    # Gaussian radial density or heavy-tailed radial density times the
    # square of a spatial differential multiplier, integrated periodically.
    for length in (1.5,2.75,4.,5.75,8.,10.5,13.,16.5,21.,29.,40.,60.):
        for order in (0,1,2,3):
            for axis in (range(5) if order==1 else (0,)):
                for nugget in (1.e-7,1.e-4,.012):
                    yield length,order,axis,nugget


@lru_cache(None)
def build(dev,n):
    a,z,idx,_,_=e.d.layout(n)
    p=z[z[:,2]==1,:2]
    ids=idx[z[:,2]==1]
    qq=e.d.short.l.array(G)[0]
    oi,oj=keys(14,dev)[-2:]
    at=qq[oi.cpu().numpy(),:2]
    assert np.array_equal(at,qq[oj.cpu().numpy(),:2])and np.array_equal(at[:9],qq[:9,:2])
    xy=np.vstack((p,at,e.d.short.l.CORE))
    assert len(xy)==437
    addr=torch.as_tensor((xy[:,None]-xy[None])%n,device=dev)
    r=addr[...,0]*n+addr[...,1]
    k=torch.fft.fftfreq(n,device=dev,dtype=D)*2*np.pi
    x,y=torch.meshgrid(k,k,indexing="ij")
    f=x*x+y*y
    P=torch.tensor(list(templates()),device=dev,dtype=D)
    l,o,ax,noise=P[:,:,None,None].unbind(1)
    g=.5*f*l.square()
    theta=(ax-1)*np.pi/4.
    shape=torch.where(ax==0,f,(x*theta.cos()+y*theta.sin()).square())
    cov=torch.where(o==3,(1.+g*.5).pow(-2.7),torch.exp((-g).clamp_min(-100.)))
    cov=cov*torch.where(o==1,shape,torch.where(o==2,f.square(),torch.ones_like(f)))
    # A spatially constant component is a separate nuisance. Avoid building
    # the field mean out of a mode with no variance.
    cov[:,0,0]=0.
    cov=cov/cov.sum((-1,-2),True)
    process=torch.fft.ifft2(cov,norm="forward").real.flatten(1)
    def factor(R):
        L=torch.linalg.cholesky(R)
        V=torch.cholesky_inverse(L)
        W=V.sum(-1)
        s=W.sum(-1)
        precision=V-W[:,:,None]*W[:,None,:]/s[:,None,None]
        center=W/s[:,None]
        logdet=2.*L.diagonal(dim1=-2,dim2=-1).log().sum(1)+s.log()
        return precision,center,logdet
    def make(where):
        mat=process[:,where]
        return mat+noise*torch.eye(where.size(0),device=dev,dtype=D)
    ids=torch.tensor(np.stack([idx[z[:,2]==j]for j in range(1,11)]),device=dev)
    hist=[]
    for block in (r[:388,:388],r[388:421,388:421],r[388:397,388:397]):
        m=make(block)
        Q,J,L=factor(m)
        hist.append((Q,L,J))
    A,ld,bias=hist[1]
    F=process[:,r[421:,388:421]]
    pred=F@A+bias[:,None]
    Y=process[:,r[421:,421:]]
    # Unknown-mean conditional covariance, with the kriging constraint.
    err=Y-pred@F.transpose(1,2)-((bias[:,None,:]@F.transpose(1,2))-
        (bias[:,None,:]@make(r[388:421,388:421])@bias[:,:,None]))
    def trace(x):return (x.diagonal(dim1=-2,dim2=-1).mean(1)-x.mean((-1,-2))).clamp_min(EPS)
    risk=(trace(err)/trace(Y)).clamp(0.,1.)
    prior=trace(Y)
    assert torch.allclose(pred.sum(-1),torch.ones_like(pred[:,:,0]),atol=2.e-5,rtol=1.e-7)
    loo=A/A.diagonal(dim1=-2,dim2=-1)[:,:,None].clamp_min(EPS)
    return ids,oi,oj,P,hist,pred,risk,prior,loo


def score(z,spec):
    Q,ld,_=spec
    N=Q.size(-1)
    a=z.flatten(0,1)
    # Each time has its own amplitude and unknown additive level.
    q=torch.einsum("bi,nij,bj->bn",a,Q,a)
    scale=a.square().mean(-1,True).clamp_min(EPS)
    value=(q/scale/(N-1)).clamp_min(1.e-14)
    nll=.5*(value.log()+ld[None]/(N-1))
    return nll.unflatten(0,z.shape[:2]),(q/(N-1)).clamp_min(EPS).unflatten(0,z.shape[:2])


def one(h,q,n):
    ids,oi,oj,P,lib,R,risk,prior,loo=build(h.device,n)
    b,m=q.shape[:2]
    history=h[:,ids].double()
    a=history.diff(dim=1)
    q=q.double()
    delta=q[:,:,oj]-q[:,:,oi]
    old=q[:,:,oi[:9]]-q[:,:,:9]
    y0=.5*(q[:,:,oi]+q[:,:,oj])
    N=rms(ctr(delta)).clamp_min(1.e-9)
    M=rms(ctr(y0)).clamp_min(1.e-8)
    cur,var=score(delta,lib[1])
    back,_=score(old,lib[2])
    power,_=score(y0,lib[1])
    past,ev=score(a,lib[0])
    model=torch.einsum("btc,klc->btkl",delta,R)
    check=torch.einsum("btc,klc->btkl",delta,loo)
    hold=rms(check)/N[...,None]
    weight=torch.arange(1,10,dtype=D,device=h.device)
    last=(past*weight[None,:,None]).sum(1,True)/weight.sum()
    full=past.mean(1,True)
    tmax=past[:,-1:]
    slope=(past[:,-3:]-past[:,2:5]).mean(1,True)
    slope=slope.clamp(-.3,.3)
    trend=(tmax+.52*slope)
    L,O,A,S=P.T
    empirical=var*prior
    conf=(empirical/(empirical+N[...,None]**2*1.e-6)).sqrt()
    price=(risk*empirical).sqrt()/N[...,None]
    logprior=-.35*(A!=0).double()-.18*(O==3).double()-.35*(S>.002).double()
    late=cur+.12*back+.27*tmax
    total=cur+.25*back+.60*last+.15*trend
    def prob(c,scale=26.,p=logprior):
        return torch.softmax(p-c*scale,-1)
    def mean(w):return torch.einsum("btk,btkc->btc",w.expand_as(cur),model)
    def limit(y,mag=1.):
        z=ctr(y)
        return z*(N*mag/rms(z)).clamp_max(1.)[...,None]+y.mean(-1,True)
    def value(c,temp=26.,pr=logprior):return mean(prob(c,temp,pr))
    def mask(ok):return torch.where(ok,logprior,logprior-1.e4)
    w=prob(total)
    primary=mean(w)
    simple=value(cur)
    soft=value(total,10.)
    reliable=value(total+.05*hold.clamp_max(4.))
    nearest=value(cur+.25*back+.2*trend)
    middle=value(total+.07*price.clamp_max(6.))
    posterior=(w*price.square()).sum(-1).sqrt()
    shrink=(1.+(posterior/.45).square()).reciprocal()
    confidence=1.-w@risk
    weighted=lambda v:(w*v).sum(-1)
    close=lambda v:v[...,None]
    # Signed alignment of consecutive exterior increments.
    align=torch.nn.functional.cosine_similarity(ctr(delta[:,:,:9]),ctr(old),dim=-1)
    inertia=align.clamp(0.,1.)
    second=mean(prob(total,72.))
    median=primary
    for j in range(4):
        cost=rms(model-median[:,:,None])
        z=w/(cost+1.e-4*N[...,None])
        median=mean(z/z.sum(-1,True))
    candidates=(limit(primary),limit(value(full)),limit(simple),primary,limit(value(total+.15*power)),middle,
        limit(soft),ctr(primary),soft,value(total,26.,mask(O==2)),value(total,26.,mask(A!=0)),
        value(total,26.,mask(A==0)),value(total,26.,mask(O==0)),value(total,26.,mask(S>.001)),
        nearest,value(last),reliable,value(cur+.25*back+full),value(total,26.,mask(L<=10.5)),value(trend),
        median,primary*close(shrink),primary*close(confidence),value(late),value(back),value(cur+.3*power),
        value(total,15.),mean(w*(1.-risk)),.5*(soft+primary),value(total,26.,mask((A==2)|(A==4))),second,
        primary*close(.4+.6*inertia))
    get=lambda a:weighted(a.expand_as(w))
    info=torch.stack((w@L,w@O,w@A,w@S,rms(ctr(primary)),confidence,posterior,get(last),get(power),
         get(back),get(trend),get(tmax),N,w.amax(-1),get(price),hold.amin(-1),align,M,
         get(cur),get(hold),weighted(empirical).sqrt(),weighted(back),w@prior,rms(simple-primary)),-1)
    y=torch.stack(candidates,2)
    assert len(VIEW)==y.size(2) and len(INFO)==info.size(2) and y.isfinite().all()and info.isfinite().all()
    return y,info


@torch.no_grad()
def solve(h,q,n,batch=24):
    rows=[one(x,y,n)for x,y in zip(h.split(batch),q.split(batch))]
    return tuple(torch.cat(v)for v in zip(*rows))
