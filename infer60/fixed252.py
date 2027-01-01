"""H252. Fixed-order reimplementation of H226. Infer a nonparametric increment spectrum from measured history.

For an initial stationary covariance model, reconstruct missing modes in
expectation. Learn a spectrum up to Nyquist, shrink toward a radial estimate
and infer across-frame decorrelation. All time pairs come from exterior data.
"""
import torch,numpy as np
from functools import lru_cache
from . import kernel208 as k
from .network80 import keys
from .design80 import ctr,rms
D=torch.double
INFO=("cv","length","risk","power","confidence","gap","history","late","trace","noise","ratio","shrink","weight",
      "coherence","error","time","state","gain","spread","length0","support","alpha","distance","score")
VIEW=("Joint","Current","Carry","Static","Daily","Flow","Balanced","Pooled","Forget","Forecast","Low","Median",
      "Pick","Lag","Smooth","Ridge","Guard","Phase","Envelope","Bayes","CarryLess","Coarse","Slow","Fast")
EPS=1.e-13


@lru_cache(None)
def layout(dev,n):
    a,z,idx,_,_=k.e.d.layout(n)
    ids=np.stack([idx[z[:,2]==t]for t in range(1,11)])
    oi,oj=keys(14,dev)[-2:]
    at=k.e.d.short.l.array(14)[0][oi.cpu().numpy(),:2]
    coords=torch.tensor(np.vstack((a[ids[0],:2],at,k.e.d.short.l.CORE)),device=dev)
    loc=((coords[:,None]-coords[None,:])%n)
    ind=loc[...,0]*n+loc[...,1]
    initial=coords[:388]%n
    ix=initial[:,0]*n+initial[:,1]
    w=torch.fft.fftfreq(n,device=dev,dtype=D)*2.*np.pi
    x,y=torch.meshgrid(w,w,indexing="ij")
    f=x.square()+y.square()
    bands=(torch.sqrt(f)*n/(2.*np.pi)).round().long().clamp_max(36)
    # A radial summary with nearest-neighbor smoothing and average mode powers.
    one=torch.nn.functional.one_hot(bands,37).reshape(-1,37).double()
    nf=one.sum(0).clamp_min(1.)
    base=torch.arange(37,device=dev,dtype=D)
    smooth=(-.5*((base[:,None]-base[None])/(.4+.06*base[:,None])).square()).softmax(-1)
    return (torch.tensor(ids,device=dev),oi,oj,ix,ind,f,one,nf,smooth)


def factor(c):
    ell=torch.linalg.cholesky(c)
    v=torch.cholesky_inverse(ell)
    h=v.sum(-1)
    t=h.sum(-1)
    Q=v-h[:,:,None]*h[:,None,:]/t[:,None,None]
    return Q,h/t[:,None]


def prior(h,n):
    ids,oi,oj,ix,ind,f,one,nf,smooth=layout(h.device,n)
    obs=h[:,ids].double()
    z=obs.diff(dim=1)
    g=rms(ctr(z)).clamp_min(1.e-9)
    x=ctr(z)/g[...,None]
    b,t,M=x.shape
    I=torch.eye(M,device=x.device,dtype=D)
    # Empirical spectral initialization based on variograms at short lags.
    addr=torch.stack((ix//n,ix%n),1)
    d=((addr[:,None]-addr[None,:]+n//2)%n-n//2).abs().sum(-1)
    i,j=torch.where(d==1)
    assert len(i)>0
    scatter=rms((x[:,3:,i]-x[:,3:,j]).flatten(1))
    l=(1./scatter.clamp_min(.01)).clamp(1.1,n*.32)
    base=(-.5*l[:,None,None].square()*f).clamp_min(-90.).exp()
    heavy=(1.+l[:,None,None].square()*f*.45).pow(-2.7)
    spectrum=base+.1*heavy
    decay=torch.arange(1,t+1,device=h.device,dtype=D).square()
    decay=decay/decay.sum()
    normalize=lambda r:r/r.sum((-1,-2),True).clamp_min(EPS)
    fft=lambda a:torch.fft.fft2(a)
    inv=lambda a:torch.fft.ifft2(a,norm="forward").real
    grid=lambda c:inv(c).flatten(1)
    def radial(c):
        v=c.flatten(1)@one/nf
        return (v@smooth.T@one.T).view(-1,n,n)
    def fill(p,noise):
        cov=grid(p)
        Q,h0=factor(cov[:,ind[:388,:388]]+noise[:,None,None]*I)
        a=x@Q
        image=x.new_zeros((b,t,n*n))
        image[:,:,ix]=a
        amp=fft(image.view(-1,t,n,n))*p[:,None]
        energy=(a*x).mean(2).clamp_min(1.e-9)
        # Diagonal posterior = prior minus squared influence. Scatter
        # absolute address differences to a periodic correlogram.
        q=x.new_zeros(b,n*n)
        from .cross243 import partitions
        flat=torch.nn.functional.pad(Q.flatten(1),(0,1))
        for dst,src in partitions(h.device,n):q[:,dst]=flat[:,src].sum(-1)
        influence=fft(q.view(-1,n,n)).real
        fraction=(p*influence).clamp(0.,1.)
        power=(amp.abs().square()/energy[...,None,None]*decay[None,:,None,None]).sum(1)
        return amp,energy,power,fraction,Q,h0
    noise=(.000003+scatter.pow(4)*.002).clamp(5.e-7,.01)
    spectrum[:,0,0]=0.
    spectrum=normalize(spectrum)
    old=spectrum
    for _ in range(7):
        A,E,P,R,_,_=fill(spectrum,noise)
        estimate=P+spectrum*(1.-R)
        # Partially pool neighboring frequencies to reduce over-fitting.
        new=.15*estimate+.85*radial(estimate)
        new[:,0,0]=0.
        spectrum=.9*normalize(new)+.1*old
    A,E,P,R,Q,h0=fill(spectrum,noise)
    # Estimate persistence from all observed consecutive increments.
    align=(x[:,1:]*x[:,:-1]).mean(-1).mean(1).clamp(-1.,1.)
    alpha=(x[:,-1]*x[:,-2]).mean(1).clamp(-1.,1.)

    cross=(A[:,1:]*A[:,:-1].conj()).sum(1)
    auto=A[:,:-1].abs().square().sum(1)
    floor=(auto.mean((1,2),True)*.025).clamp_min(1.e-12)
    gain=(cross+floor*alpha[:,None,None])/(auto+floor)
    gain=gain/gain.abs().clamp_min(1.)
    return spectrum,Q,h0,A[:,-1],gain,alpha,align,l,noise,scatter,g[:,-1],x[:,-1],E[:,-1]


def one(h,q,n):
    ids,oi,oj,ix,ind,f,one,nf,smooth=layout(h.device,n)
    spectrum,Q,h0,A,gain,alpha,align,l,noise,scatter,scale,latest,e=prior(h,n)
    delta=q[...,oj].double()-q[...,oi].double()
    b,m,_=delta.shape
    power=rms(ctr(delta)).clamp_min(1.e-9)
    old=q[...,oi[:9]].double()-q[...,:9].double()
    agree=(ctr(old)*ctr(delta[:,:,:9])).mean(-1)/(rms(ctr(old))*rms(ctr(delta[:,:,:9]))).clamp_min(EPS)
    eye=torch.eye(33,device=delta.device,dtype=D)
    inv=lambda s:torch.fft.ifft2(s,norm="forward").real.flatten(1)
    c=inv(spectrum)[:,ind[388:,388:]]
    history=inv(spectrum)[:,ind[388:,:388]]
    w=history@Q+h0[:,None]
    center=(w@latest[...,None])[...,0]*scale[:,None]
    current=delta
    def calc(C,mean,reqnoise):
        invert,bias=factor(C[:,:33,:33]+eye*reqnoise[:,None,None])
        H=C[:,33:,:33]
        B=H@invert+bias[:,None]
        y=current-mean[:,None,:33]
        z=mean[:,None,33:]+y@B.mT
        check=y@invert/invert.diagonal(dim1=-2,dim2=-1)[:,None]
        sq=(y@invert*y).mean(-1).clamp_min(EPS)
        Y=C[:,33:,33:]
        err=Y-H@B.mT-B@H.mT+B@(C[:,:33,:33]+eye*reqnoise[:,None,None])@B.mT
        trace=lambda V:(V.diagonal(dim1=-2,dim2=-1).mean(1)-V.mean((1,2))).clamp_min(1.e-13)
        risk=trace(err)[:,None].sqrt()*sq.sqrt()/power
        return z,rms(check)/power,risk,trace(err)/trace(Y),trace(Y)
    n0=noise
    zero=center*0.
    base,cv,risk,sens,density=calc(c,zero,n0)
    lo,_,_,_,_=calc(c,zero,n0*.02)
    hi,_,_,_,_=calc(c,zero,n0*50.)
    def transport(a):
        # Coupling an earlier measured increment to a current one with
        # a frequency-specific correlation on the unit disk is PSD.
        cross=inv(spectrum*a)[:,ind[388:,:388]]
        avg=(cross@Q+h0[:,None])
        mean=(avg@latest[...,None])[...,0]*scale[:,None]
        # Condition on the historic contrast, then profile a new constant.
        cov=c-cross@Q@cross.mT
        return calc(cov,mean,n0)
    dt=(.5*align+.5*alpha).clamp(0.,.998)
    v1=transport(dt[:,None,None].pow(2))
    v2=transport(dt[:,None,None].pow(5))
    moving=transport(gain.pow(3))
    items=[(base,cv,risk,sens,density),v1,v2,moving]
    vals=torch.stack([item[0]for item in items],2)
    errors=torch.stack([item[1]for item in items],2)
    risks=torch.stack([item[2]for item in items],2)
    # Match the decay using observed spatial PRESS and a sensitivity penalty.
    weight=(-3.*(errors+.25*risks+1.e-6).log()).softmax(-1)
    pool=(weight[...,None]*vals).sum(2)
    ix0=torch.arange(b,device=h.device)[:,None]
    iq=torch.arange(m,device=h.device)[None]
    take=vals[ix0,iq,weight.argmax(-1)]
    # Also include the last history as a direct predictor for field changes.
    limit=lambda z:ctr(z)*(.75*power/rms(ctr(z))).clamp_max(1.)[...,None]+z.mean(-1,True)
    mix=lambda z:limit(z)
    trend=delta.new_zeros(b,m,16)+center[:,None,33:]
    shrink=(1.+(risk/.32).square()).reciprocal()
    scale_out=lambda z,t:z*t[...,None]
    primary=mix(pool)
    med=.75*pool+.25*base
    out=torch.stack((primary,base,v1[0],v2[0],moving[0],.5*(base+moving[0]),
              .5*(v1[0]+v2[0]),med,lo,trend,hi,.5*(base+hi),take,limit(.5*(base+trend)),limit(med),
              .75*base,scale_out(pool,shrink),.5*(pool+moving[0]),.5*(pool+v1[0]),scale_out(base,shrink),
              .25*v1[0]+.75*base,.5*(lo+base),.5*(pool+v2[0]),.5*(lo+hi)),2)
    rep=lambda v:v[:,None].expand(-1,m)
    info=torch.stack([cv,rep(l),risk,power,rep(sens),power/scale[:,None],rep(align),rep(alpha),rep(density),
         rep(noise),rep(scatter),shrink,weight[:,:,0],agree,errors.amin(-1),risks.amin(-1),rep(e),
         rms(ctr(pool))/power,rms(ctr(pool-base))/power,rep(dt),rep(rms(A.abs().flatten(1))),weight[:,:,3],
         errors[:,:,3],weight[:,:,1]],-1)
    assert out.isfinite().all()and info.isfinite().all() and out.size(2)==len(VIEW)and info.size(2)==len(INFO)
    return out,info


@torch.no_grad()
def solve(h,q,n,batch=12):
    out=[one(x,y,n)for x,y in zip(h.split(batch),q.split(batch))]
    return tuple(torch.cat(v)for v in zip(*out))
