"""H243. Reconstruct an increment using a fitted cross-spectrum of state and changes.

Fit from one history. Use translations to make three-channel moments
stationary in space. The pilot innovations can affect several axes of the
hidden response differently. No timestamps or second query are inputs.
"""
from functools import lru_cache
import torch,numpy as np
from . import spectrum226 as spec,prepare188 as layout
from .design80 import ctr,rms
from .network80 import keys

D=torch.double
EPS=1.e-13
BAND=36
MODES=("Dynamic","Isotropic","Memory","Anisotropic","Static","Instant","WeakerPhase","Reversed","NoState","Unscaled","SeparatePSD","Short","Wide","Rigid","Soft","Antiphase")
TAG=("cv","nll","length","state","pilot","energy","risk","corr","gain","rough","force","power")


@lru_cache(None)
def details(device,n):
    ids,lo,hi,which,ind,w,basis,count,gauss=spec.layout(device,n)
    # 0 = centered state at t-1, 1 = current increment,
    # 2 = increment at the nine pilot sites ending at t-1.
    site=torch.cat([torch.arange(33,device=device),torch.arange(33,device=device),
                    torch.arange(9,device=device),torch.arange(33,49,device=device)])
    order=torch.as_tensor([0]*33+[1]*33+[2]*9+[1]*16,device=device)
    index=(order[:,None]*3+order[None,:])*n*n+ind[site[:,None]+388,site[None,:]+388]
    # A location is a group of 2 or 3 entries. Compute block PRESS.
    rows=[torch.stack([torch.arange(i,i+j,device=device)+l for l in stride],1)for i,j,stride in
          ((0,9,(0,33,66)),(9,24,(0,33)))]
    eye=torch.eye(3,dtype=D,device=device)
    o=eye[order]
    uv=(torch.fft.fftfreq(n,dtype=D,device=device)*n)
    x,y=torch.meshgrid(uv,uv,indexing="ij")
    phase=torch.stack([x,y],-1).flatten(0,1)
    phase=phase/phase.square().sum(1,True).clamp_min(1.).sqrt()
    # Odd angular harmonics transform with the wavevector. Drop Nyquist
    # components to keep real-space cross covariance real.
    phase[phase.abs().amax(1)==0.]=0.
    phase[(x.abs().eq(n/2)|y.abs().eq(n/2)).flatten()]=0.
    b=torch.cat([phase[:,j,None]*basis for j in range(2)],-1)
    s=torch.block_diag(gauss,gauss)
    assert len(lo)==len(hi)==33 and index.shape==(91,91)
    return (ids,lo,hi,which,ind,w,basis,count,gauss,index,rows,o,order,b,s)


def fault(obs):
    # Observable spatial differences set nugget and initial correlation.
    return rms(ctr(obs)).clamp_min(1.e-10)


@lru_cache(None)
def partitions(dev,n):
    # Fixed-order sum by displacement. CUDA scatter_add uses atomic adds,
    # which can otherwise change the last bits on repeated calls.
    ind=details(dev,n)[4][:388,:388].flatten().cpu().numpy()
    ids=np.argsort(ind,kind="stable")
    dst,start,size=np.unique(ind[ids],return_index=True,return_counts=True)
    pairs=[]
    for k in (1,2,4,8,16,32,64,128,256,512):
        mask=(size>k//2)&(size<=k)
        if not mask.any():continue
        j=np.arange(k)[None,:]
        source=ids[np.minimum(start[mask,None]+j,len(ids)-1)]
        source=np.where(j<size[mask,None],source,len(ids))
        pairs.append(tuple(torch.tensor(x,dtype=torch.long,device=dev)for x in (dst[mask],source)))
    return pairs


def project(v,n,geom,steps=4):
    ids,lo,hi,loc,ind,f,basis,count,gauss=geom[:9]
    b,t,k=v.shape
    u=ctr(v)/fault(v)[...,None]
    I=torch.eye(k,dtype=D,device=v.device)
    xy=torch.stack([loc//n,loc%n],1)
    i,j=torch.where((((xy[:,None]-xy[None,:]+n//2)%n-n//2).abs().sum(-1))==1)
    rough=rms((u[:,:,i]-u[:,:,j]).flatten(1)).clamp(.001,1.6)
    l=rough.reciprocal().clamp(.8,n*.42)
    nug=(1.e-7+rough.pow(4)*.001).clamp(1.e-7,.01)
    freq=l[:,None,None].square()*f
    init=torch.exp((-.5*freq).clamp_min(-100.))+.020*(1.+freq*.5).pow(-2.7)
    normalize=lambda x:x/x.sum((1,2),True).clamp_min(EPS)
    init[:,0,0]=0.
    init=normalize(init)
    psd=init
    for step in range(steps+1):
        cov=torch.fft.ifft2(psd,norm="forward").real.flatten(1)
        gram=cov[:,ind[:388,:388]]+nug[:,None,None]*I
        q,_=spec.factor(gram)
        alpha=u@q
        x=v.new_zeros(b,t,n*n)
        x[:,:,loc]=alpha
        amp=torch.fft.fft2(x.view(b,t,n,n))*psd[:,None]
        energy=(alpha*u).mean(-1).clamp_min(1.e-12)
        amp=amp/energy.sqrt()[...,None,None]
        r=v.new_zeros(b,n*n)
        flat=torch.nn.functional.pad(q.flatten(1),(0,1))
        for dst,src in partitions(v.device,n):r[:,dst]=flat[:,src].sum(-1)
        influence=(torch.fft.fft2(r.view(b,n,n)).real*psd).clamp(0.,1.)
        if step==steps:break
        update=amp.abs().square().mean(1)+(1.-influence)*psd
        radial=(((update.flatten(1)@basis)/count)@gauss.T)@basis.T
        posterior=.88*radial.view(b,n,n)+.12*update
        posterior[:,0,0]=0.
        psd=.04*init+.96*normalize(posterior)
    return amp,psd,influence,rough,l,nug


def hermitian(z):
    return (z+z.transpose(1,2).conj())*.5


def spectrum(h,n,steps=5):
    g=details(h.device,n)
    ids,lo,hi,i0,ind,f,basis,count,gauss,index,rows,o,order,orient,S=g
    u=h[:,ids].double()
    d=u.diff(dim=1)
    ah,p0,f0,l0,a0,e0=project(u,n,g,steps)
    ad,p1,f1,l1,a1,e1=project(d,n,g,steps)
    # Eight consecutive centered triples. All use measured sites only.
    z=torch.stack((ah[:,1:-1],ad[:,1:],ad[:,:-1]),2)
    w=torch.arange(1,9,dtype=D,device=u.device).sqrt()
    w=w/w.sum()
    # Covariance between complex Fourier amplitudes with directed phase.
    c=(z[:,:,:,None]*z[:,:,None,:].conj()*w[None,:,None,None,None,None]).sum(1)
    psd=torch.stack((p0,p1,p1),1)
    known=torch.stack((f0,f1,f1),1)
    prior=(1.-known)*psd
    diag=torch.arange(3,device=u.device)
    c[:,diag,diag]+=prior
    c[:,:, :,0,0]=0.
    b=len(h)
    p=c.flatten(3)
    real=((p.real@basis/count)@gauss.T)@basis.T
    imag=((p.imag@orient/count.repeat(2))@S.T)@orient.T*2.
    uniform=real.view_as(c.real)
    smooth=torch.complex(real,imag).view_as(c)
    # Odd smoothing can violate PSD. Project each small Hermitian block
    # using a conservative row-sum fallback, independent of the answers.
    def correlation(v):
        d0=v[:,diag,diag].real.clamp_min(1.e-23).sqrt()
        return v/(d0[:,:,None]*d0[:,None,:])
    def valid(v):
        # Lower 3 by 3 eigenvalue analytically bounded via Gershgorin.
        r=correlation(v)
        a=r.abs().sum(2)-r[:,diag,diag].real
        b0=a.amax(1).clamp_min(1.)[:,None,None]
        res=v/b0
        res[:,diag,diag]=v[:,diag,diag]
        return hermitian(res)
    odd=valid(smooth)
    even=uniform.to(c.dtype)
    scales=torch.stack((fault(u[:,1:-1]),fault(d[:,1:]),fault(d[:,:-1])),1)
    # Use recent relative channel scales to transport the three units.
    base=(scales.log()*w[None,None,:]).sum(2).exp()
    zero=torch.zeros_like(c)
    zero[:,diag,diag]=psd.to(c.dtype)
    ag=(ctr(d[:,1:])*ctr(d[:,:-1])).mean(2)/(fault(d[:,1:])*fault(d[:,:-1]))
    return c,odd,even,zero,base,torch.stack([e0,e1,e1],1),ag.mean(1),a1,l1


def spatial(c,index):
    # Equally scaled marginal variances separate the choice of a
    # cross-spectrum from the choice of observable channel units.
    a=torch.arange(3,device=c.device)
    total=c[:,a,a].real.sum((2,3)).clamp_min(1.e-15).sqrt()
    v=c/(total[:,:,None,None,None]*total[:,None,:,None,None])
    dense=torch.fft.ifft2(v,norm="forward").real.flatten(1)
    K=dense[:,index]
    return (K+K.mT)*.5


def solve_system(C,X,sigma,geom):
    # Multivariate universal kriging with three unknown means. Fit to
    # one request only. Precompute grouped leave-one-site errors.
    rows,o,ids=geom[10:13]
    b,m,_=X.shape
    op=o[:75]
    K=C[:,:75,:75]+torch.diag_embed(sigma[:,ids[:75]])
    cross=C[:,75:,:75]
    W=torch.cholesky_inverse(torch.linalg.cholesky(K))
    V=W@op
    U=torch.linalg.solve(op.T@V,V.mT)
    P=W-V@U
    B=cross@P+o[None,75:]@U
    est=X@B.mT
    residual=X@P
    press=[]
    for r in rows:
        block=P[:,r[:,:,None],r[:,None,:]]
        d=residual[:,:,r]
        per=torch.linalg.solve(block,d.permute(0,2,3,1))
        press.append(per.permute(0,3,1,2))
    score=rms(torch.cat([r[...,1]for r in press],-1))
    state=rms(torch.cat([r[...,0]for r in press],-1))
    lag=rms(press[0][...,2])
    cond=C[:,75:,75:]-B@cross.mT-cross@B.mT+B@K@B.mT
    cov=(cond+cond.mT)*.5
    diag=(cov.diagonal(dim1=1,dim2=2).mean(1)-cov.mean((1,2))).clamp_min(0.)
    density=(residual*X).mean(2).clamp_min(1.e-12)
    size=diag[:,None].sqrt()*density.sqrt()
    nll=torch.linalg.slogdet(K)[1]+torch.linalg.slogdet(op.T@V)[1]
    nll=.5*(nll[:,None]/72.+density.log())
    return est,score,state,lag,size,nll,density,B


def unroll(h,q,n,steps=5):
    geo=details(h.device,n)
    lo,hi,ix,ids=geo[1],geo[2],geo[9],geo[12]
    late=q[...,lo].double()
    inc=q[...,hi].double()-late
    back=late[:,:,:9]-q[:,:,:9].double()
    packet=torch.cat([late,inc,back],2)
    c,odd,even,zero,base,nug,agree,length,rough=spectrum(h,n,steps)
    b,m=packet.shape[:2]
    current=torch.stack((fault(late),fault(inc),fault(back)),2)
    now=current[:,:,1]
    histories=base[:,None].expand(-1,m,3)
    mixed=(histories*current).sqrt()
    blocks=[spatial(v,ix)for v in (c,odd,even,zero)]
    def toggle(A,channel=None,sign=None):
        if sign is None:
            p=(ids==channel)
            return A*(p[:,None]==p[None,:])
        w=1.-2.*(ids==sign).double()
        return A*w[:,None]*w[None,:]
    dyn=.34*blocks[0]+.41*blocks[1]+.23*blocks[2]+.02*blocks[3]
    st=.02*blocks[3]+.98*blocks[2]
    revindex=ix%(n*n)
    flipped=(ix//(n*n))*n*n+((-((revindex//n)))%n)*n+(-(revindex%n))%n
    reverse=spatial(.34*c+.41*odd+.23*even+.02*zero,flipped)
    # State and previous increments are removed through zero cross-channel
    # blocks in the current-only estimate.
    static=toggle(toggle(dyn,channel=0),channel=2)
    phi=[
         (dyn,mixed,1.),(st,mixed,1.),(.80*blocks[0]+.20*blocks[3],histories,1.),
         (.88*blocks[0]+.12*blocks[1],mixed,1.),(static,mixed,1.),(toggle(dyn,channel=2),mixed,1.),
         (.34*blocks[0]+.64*blocks[2]+.02*blocks[3],mixed,1.),(reverse,mixed,1.),
         (toggle(dyn,channel=0),mixed,1.),(dyn,histories,1.),
         (blocks[3],current,1.),(dyn,current,1.),(dyn,mixed,14.),
         (dyn,mixed,.06),(.5*st+.5*static,mixed,1.),(toggle(dyn,sign=1),mixed,1.)]
    assert len(phi)==len(MODES)
    y=[]
    info=[]
    for mat,scale,k in phi:
        instruments=scale[:,:,ids[:75]]
        u=packet/instruments
        pred,cv,level,lag,uncert,nll,sq,B=solve_system(mat,u,nug*k+1.e-8,geo)
        ans=pred*scale[:,:,1,None]
        ratio=scale[:,:,1]/now
        r=rms(ctr(ans))/now
        signal=length[:,None].expand_as(r)
        diag=torch.stack([cv*ratio,nll,signal,level*scale[:,:,0]/current[:,:,0],
               lag*scale[:,:,2]/current[:,:,2],r,uncert*ratio,agree[:,None].expand_as(r),
               torch.linalg.vector_norm(B,dim=(1,2))[:,None].expand_as(r),rough[:,None].expand_as(r),
               (now/base[:,1,None]),sq],-1)
        y.append(ans)
        info.append(diag)
    y=torch.stack(y,2)
    info=torch.stack(info,2)
    assert y.isfinite().all()and info.isfinite().all()
    return y,info


@torch.no_grad()
def solve(h,q,n,batch=12):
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
