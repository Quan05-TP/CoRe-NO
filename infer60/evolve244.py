"""H244. Identify a local evolution law before conditioning on late readings.

The scalar field is observed through a gappy exterior aperture. Preserve
complex phase on a finite torus, fit a one-step map with lag and triad
features per trajectory, and propagate competing hidden ages. All inference
uses measured values only. No tuning from the sealed release.
"""
import torch,numpy as np
from functools import lru_cache
from . import cross243 as w,prepare188 as layout
from .design80 import ctr,rms

D=torch.double
C=torch.cdouble
VARIANTS=("Lift","Linear","Markov","Oscillator","Persistence","Smooth","Coarse","Fine","Ridge")
RULES=("Assim","Open","Hard","Flat")
MODES=tuple(k+"_"+r for k in VARIANTS for r in RULES)
TAG=("cv","nll","age","state","pilot","energy","risk","entropy","gain","innovation","history","fit")
T=8


@lru_cache(None)
def operator(dev,n,r,damp):
    g=w.details(dev,n)
    xy=torch.stack((g[3]//n,g[3]%n),1).double()
    late=layout.short.l.array(14)[0][g[1].cpu().numpy(),:2]
    view=torch.as_tensor(np.vstack((late,layout.short.l.CORE)),device=dev,dtype=D)
    a=torch.arange(-r,r+1,device=dev)
    ij=torch.cartesian_prod(a,a)
    k=ij.T.double()
    wave=lambda z:torch.exp((2j*np.pi/n)*(z@k))
    S=wave(xy)
    shift=wave(view)
    power=k.square().sum(0)
    cost=damp*(1.+power).pow(2.5)
    gram=S.mH@S+torch.diag(cost)
    op=torch.linalg.solve(gram,S.mH)
    # Evaluate all quadratic products without wrap on the retained modes.
    width=4*r+1
    addr=(ij[:,0]%width)*width+(ij[:,1]%width)
    return op,shift,k,power,width,addr


def features(z,d,geom,kind):
    _,_,freq,p,width,idx=geom
    x,y=1j*freq
    power=p.clamp_min(1.)
    at=[z,z*x,z*y,-p*z,p.square()*z,z*x*y,z*(x*x-y*y),
        z*x*p,z*y*p]
    if kind!="Markov":at.extend([d,d*x,d*y,-p*d,d*p.square()])
    if kind!="Linear":
        # Each nonlinear product uses a dealiased virtual grid. The field
        # is dimensionless. The signed coefficients are learned anew.
        def grid(s):
            v=s.new_zeros(*s.shape[:-1],width*width)
            v[...,idx]=s
            return torch.fft.ifft2(v.unflatten(-1,(width,width)),norm="forward").real
        def tofreq(s):return torch.fft.fft2(s,norm="forward").flatten(-2)[...,idx]
        hz=grid(torch.stack((z,z*x,z*y,-z*y/power,z*x/power),-2))
        u,ux,uy,vx,vy=hz.unbind(-3)
        quad,adv,react,fluid=tofreq(torch.stack([u.square(),ux.square()+uy.square(),u.pow(3),vx*ux+vy*uy],-3)).unbind(-2)
        at.extend([quad*x,quad*y,quad,-p*quad,adv,react,fluid])
    return torch.stack(at,-1)


def fit(z,geom,kind):
    y=z.diff(dim=1)
    X=features(z[:,1:-1],y[:,:-1],geom,kind)
    F=X.flatten(1,2)
    t=y[:,1:].flatten(1)
    a=torch.linalg.vector_norm(F,dim=1).clamp_min(1.e-10)
    b=F/a[:,None]
    strength=.005 if kind=="Ridge" else .00004
    eye=torch.eye(F.shape[2],device=F.device,dtype=D)
    beta=torch.linalg.solve((b.mH@b).real+strength*eye,(b.mH@t[:,:,None]).real)
    beta=beta.squeeze(-1)/a
    pred=(F*beta[:,None,:]).sum(-1)
    err=torch.linalg.vector_norm(t-pred,dim=1)/torch.linalg.vector_norm(t,dim=1).clamp_min(1.e-9)
    def step(c,l):
        return (features(c,l,geom,kind)*beta[:,None,:]).sum(-1)
    return step,err


def oscillator(z):
    y=z.diff(dim=1)
    F=torch.stack((z[:,1:-1],y[:,:-1]),-1).transpose(1,2)
    a=torch.linalg.vector_norm(F,dim=2).clamp_min(1.e-6)
    b=F/a[:,:,None]
    eye=torch.eye(2,device=z.device,dtype=D)
    Y=y[:,1:].transpose(1,2)
    L=torch.linalg.solve(b.mH@b+.001*eye,b.mH@Y[:,:,:,None])
    beta=L.squeeze(-1)/a
    res=Y-(F*beta[:,:,None]).sum(-1)
    err=torch.linalg.vector_norm(res,dim=(1,2))/torch.linalg.vector_norm(Y,dim=(1,2)).clamp_min(1.e-9)
    def step(c,l):return c*beta[...,0]+l*beta[...,1]
    return step,err


def amplitude(s):return torch.linalg.vector_norm(s,dim=-1).clamp_min(1.e-10)


def roll(u,n,kind):
    r={"Fine":9,"Coarse":4}.get(kind,6)
    damp={"Smooth":.0004,"Coarse":.000002,"Fine":.00005}.get(kind,.000007)
    geom=operator(u.device,n,r,damp)
    A,B,k,p,_,_=geom
    unit=w.fault(u).log().mean(1).exp()
    offset=u.mean((1,2),True)
    z=((u-offset)/unit[:,None,None]).to(C)@A.mT
    if kind=="Oscillator":step,err=oscillator(z)
    elif kind=="Persistence":
        step=lambda c,l:l
        err=amplitude(z.diff(dim=1).diff(dim=1)).mean(1)/amplitude(z.diff(dim=1)).mean(1)
    else:step,err=fit(z,geom,kind)
    d=z.diff(dim=1)
    scale=amplitude(d[:,-4:]).amax(1)
    limit=d[:,-4:].abs().amax(1)*3.+scale[:,None]*.07
    bound=amplitude(z[:,-4:]).amax(1)*2.5
    v,l=z[:,-1],d[:,-1]
    out=[]
    def read(x):return (x@B.mT).real
    for j in range(T):
        nxt=step(v,l)
        # Clip extrapolation outside historical shells before updating.
        nxt=nxt*(limit/nxt.abs().clamp_min(1.e-12)).clamp_max(1.)
        nxt=nxt*((scale*2.4)/amplitude(nxt)).clamp_max(1.)[:,None]
        a=v+nxt
        a=a*(bound/amplitude(a)).clamp_max(1.)[:,None]
        nxt=a-v
        obs=read(nxt)
        out.append(torch.cat((read(v)[:,:33],obs[:,:33],read(l)[:,:9],obs[:,33:]),1))
        v,l=a,nxt
    y=torch.stack(out,1)*unit[:,None,None]
    y[:,:,:33]+=offset
    return y,err


def unroll(h,q,n,steps=4):
    geo=w.details(h.device,n)
    lo,hi,ix,ids=geo[1],geo[2],geo[9],geo[12]
    late=q[...,lo].double()
    inc=q[...,hi].double()-late
    back=late[:,:,:9]-q[:,:,:9].double()
    packet=torch.cat([late,inc,back],2)
    c,odd,even,zero,base,nug,agree,length,rough=w.spectrum(h,n,steps)
    b,m=packet.shape[:2]
    assert m==2
    u=h[:,geo[0]].double()
    now=w.fault(inc)
    scale=base[:,None,ids[:75]]
    prior=.27*w.spatial(c,ix)+.23*w.spatial(odd,ix)+.30*w.spatial(even,ix)+.20*w.spatial(zero,ix)
    y=[]
    info=[]
    age=torch.arange(1,T+1,dtype=D,device=h.device)
    for kind in VARIANTS:
        path,fiterr=roll(u,n,kind)
        residual=(packet[:,:,None]-path[:,None,:,:75])/scale[:,:,None]
        ans,cv,st,lg,unc,nll,power,operator=w.solve_system(prior,residual.flatten(1,2),nug*6.+1.e-7,geo)
        gain=torch.linalg.vector_norm(operator,dim=(1,2))[:,None].expand(-1,m)
        def view(a):return a.view(b,m,T)
        a=ans.view(b,m,T,16)*base[:,None,None,1,None]
        sharp=(-view(nll)*16.).softmax(2)
        hard=torch.nn.functional.one_hot(sharp.argmax(2),T).double()
        flat=torch.ones_like(sharp)/T
        raw=path[:,None,:,75:].expand(-1,m,T,-1)
        for prob,v in ((sharp,raw+a),(sharp,raw),(hard,raw+a),(flat,raw+a)):
            def avg(s):return (prob*view(s)).sum(2)
            pred=(prob[:,:,:,None]*v).sum(2)
            risk=(prob*rms(ctr(v-pred[:,:,None])).square()).sum(2).sqrt()
            ratio=base[:,1,None]/now
            diag=torch.stack((avg(cv)*ratio,avg(nll),(prob*age).sum(2),avg(st),avg(lg),
                 rms(ctr(pred))/now,avg(unc)*ratio+risk/now,-(prob*prob.clamp_min(1.e-30).log()).sum(2),
                 gain,avg(power),ratio,fiterr[:,None].expand(-1,m)),-1)
            y.append(pred)
            info.append(diag)
    y=torch.stack(y,2)
    info=torch.stack(info,2)
    assert y.isfinite().all()and info.isfinite().all()
    return y,info


@torch.no_grad()
def solve(h,q,n,batch=16):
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
