"""H184. Infer nonlinear propagation on a family of low-dimensional initial data.
Only the field samples at the historical or current addresses enter a fit.
"""
import numpy as np,torch
from functools import lru_cache
from . import short170 as short,network80 as n,law157 as z
from .design80 import ctr,rms
D=torch.double
G=14
L=2.*np.pi/128.
NAMES=("linear","local","flux","curl")
HORIZON=tuple(range(11,19))
EPS=1.e-22


@lru_cache(None)
def layout(dev):
    coord,uniq,idx,_=short.layout(G)
    hist=uniq[uniq[:,2]==1,:2]
    ix=np.stack([idx[uniq[:,2]==t]for t in range(1,11)])
    assert all(np.array_equal(coord[j,:2],hist)for j in ix)
    ix0=idx[uniq[:,2]==0]
    axes=np.asarray([(i,j)for i in range(5)for j in range(-4,5)if i>0 or j>0],float)
    loc=short.l.array(G)[0][:,:2]
    core=short.l.CORE
    def basis(x):
        p=x@axes.T*L
        return np.c_[np.cos(p),-np.sin(p)]
    E=basis(coord[ix0,:2])
    F=basis(hist)
    w=np.tile((axes**2).sum(-1),2)
    prior=np.exp(.925*(w-1.)).clip(1.,1.e7)
    A=np.r_[E,F]
    def fit(b,mag):
        return np.linalg.solve(b.T@b+mag*np.diag(prior**2),b.T)
    H=fit(F,1.e-6)
    diff=(np.tile(axes,(2,1))*L)
    n0=len(axes)
    def multiply(v):return np.c_[F[:,n0:],-F[:,:n0]]*v[None]
    u,v=diff.T
    r=u*u+v*v
    # Spectral derivatives for exterior-only model initialization.
    deriv=np.stack([-F*r,multiply(u),multiply(v),multiply(v/r),multiply(u/r)],0)
    pts=np.r_[hist,loc,core]
    return tuple(torch.as_tensor(np.ascontiguousarray(x),device=dev)for x in
                 (ix0,ix,axes,prior,E,F,H,deriv,pts))


def initialize(h):
    ix0,ix,axes,prior,E,F,H,J,pts=layout(h.device)
    data=h[:,ix].double()
    first=h[:,ix0].double()
    y0=(data[:,0]+data[:,1])*.5
    amp=y0@H.T
    lap,dx,dy,a,b=(amp@J.transpose(-1,-2)).unbind(0)
    y=data[:,1]-data[:,0]
    force=L*pts[:388].sum(-1)
    S=force.sin().expand_as(y)
    C=force.cos().expand_as(y)
    lib=torch.stack([lap,y0-y0**3,-(dx+dy)*y0,a*dx-b*dy,S,C],-1)
    cols=((0,),(0,1),(0,2),(0,3,4,5))
    fit=[]
    raw=[]
    for j,sel in enumerate(cols):
        X=lib[:,:,list(sel)]
        R=torch.eye(len(sel),device=h.device,dtype=D)*1.e-9
        c=torch.linalg.solve(X.transpose(-2,-1)@X+R,(X.transpose(-2,-1)@y[...,None]))[:,:,0]
        c[:,0]=c[:,0].clamp(.05,37.)
        if j==1:c[:,1]=c[:,1].clamp(.000001,.4)
        if j==2:c[:,1]=c[:,1].clamp(.000001,5.)
        if j==3:
            c[:,1]=c[:,1].clamp(-.07,.07)
            c[:,2:]=c[:,2:].clamp(-.03,.03)
        err=rms(y-(X@c[...,None])[:,:,0])/rms(y).clamp_min(EPS)
        fit.append(err+(.0,.006,.006,.009)[j])
        raw.append(c)
    fit=torch.stack(fit,-1)
    win=fit.argmin(-1)
    # The field is extrapolated to t=0 only to initialize optimization.
    u=3.*data[:,0]-3.*data[:,1]+data[:,2]
    M=torch.cat((E,F),0)
    init=torch.cat((first,u),1)@torch.linalg.solve(M.T@M+1.e-5*torch.diag(prior**2),M.T).T
    return win,raw,fit,init,data,first


@lru_cache(None)
def geometry(dev,size):
    _,_,axes,prior,_,_,_,_,pts=layout(dev)
    k=torch.fft.fftfreq(size,device=dev,dtype=D)*size
    a,b=torch.meshgrid(k,k,indexing="ij")
    x,y=a*L,b*L
    r=x*x+y*y
    cut=(a.abs()<=size//3)&(b.abs()<=size//3)
    axis=torch.arange(size,device=dev,dtype=D)*2.*np.pi/size
    phase=axis[None,:]+axis[:,None]
    force=torch.stack((phase.sin(),phase.cos()))
    col=torch.arange(size,device=dev,dtype=D)[:,None]*2.*np.pi/size
    base=(col[:,:,None]*axes[:,0]+col.T[:,:,None]*axes[:,1])
    start=torch.cat((base.cos(),-base.sin()),-1).flatten(0,1).T.contiguous()
    def fourier(u):
        return torch.exp(1j*u[:,None]*k*L)
    # Split the observation map to avoid a large dense nonuniform FFT.
    U=fourier(pts[:,0])
    V=fourier(pts[:,1])
    return start,x,y,r,cut,force,U,V


def advance(u,theta,kind,nsteps,geom):
    start,x,y,r,cut,force,U,V=geom
    h=1./max(1,nsteps)
    decay=torch.exp(-theta[:,0,None,None]*r*h)
    fft=torch.fft.fft2
    inv=lambda z:torch.fft.ifft2(z).real
    if kind==0:return inv(fft(u)*decay)
    c=theta[:,1,None,None]*h
    if kind==1:
        scale=torch.exp(-c)
        def reaction(y):return y*torch.rsqrt((scale+(1.-scale)*y.square()).clamp_min(.01))
        for _ in range(nsteps):u=reaction(inv(fft(reaction(u))*decay))
        return u
    if kind==2:
        deriv=(-.5j*(x+y))*cut
        if nsteps<0:
            # Local step-size estimate with a frame-aligned last step.
            # Use one clock per recording. Each trajectory stops independently.
            budget=torch.ones_like(c)
            speed=theta[:,1,None,None].clamp_min(1.e-6)
            for it in range(252):
                dt=torch.minimum(budget,.175/(speed*u.abs().amax((-2,-1),True).clamp_min(.001)))
                v=fft(u)
                a=deriv*fft(u.square())
                b=deriv*fft(inv(v+dt*speed*a).square())
                u=inv((v+dt*speed*(a+b)*.5)*torch.exp(-dt*theta[:,0,None,None]*r)).clamp(-8.,8.)
                budget=budget-dt
                if it%12==11 and not (budget>1.e-9).any():break
            assert not (budget>1.e-7).any()
            return u
        for _ in range(nsteps):
            v=fft(u)
            a=deriv*fft(u.square())
            trial=inv(v+c*a)
            b=deriv*fft(trial.square())
            u=inv((v+.5*c*(a+b))*decay).clamp(-8.,8.)
        return u
    assert kind==3
    f=theta[:,2:]@force.flatten(1)
    f=h*f.reshape_as(u)
    rr=r.clamp_min(1.e-12)
    grad=torch.stack((x,y,y/rr,x/rr))*1j
    def adv(u):
        g1,g2,v1,v2=inv(fft(u)[:,None]*grad).unbind(1)
        return c*(v1*g1-v2*g2)+f
    half=decay.sqrt()
    for _ in range(nsteps):
        a=inv(fft(u)*half)
        b=a+adv(a)*.5
        u=inv(fft(a+adv(b)*1.)*half).clamp(-25.,25.)
    return u


def project(u,geom,ix):
    start,_,_,_,_,_,U,V=geom
    ft=torch.fft.fft2(u,norm="forward")
    return ((U[ix]@ft)*V[ix]).sum(-1).real


def forward(x,kind,frames,size,steps,selection=slice(0,388)):
    geom=geometry(x.device,size)
    u=(x[:,:80]@geom[0]).reshape(-1,size,size)
    rows=[]
    for i in range(1,max(frames)+1):
        u=advance(u,x[:,80:],kind,steps,geom)
        if i in frames:rows.append(project(u,geom,selection))
    return torch.stack(rows,1)


def constrain(x,j):
    a=x[:,:80].clamp(-8.,8.)
    c=x[:,80:].clone()
    c[:,0]=c[:,0].clamp(.03,38.)
    if j==1:c[:,1]=c[:,1].clamp(0.,.42)
    elif j==2:c[:,1]=c[:,1].clamp(0.,5.2)
    elif j==3:
        c[:,1]=c[:,1].clamp(-.09,.09)
        c[:,2:]=c[:,2:].clamp(-.045,.045)
    return torch.cat([a,c],-1)


def refine(x,kind,data,first,frames,size,steps,iters,reg=5.e-11):
    ix0,ix,axes,prior,E,F,H,J,pts=layout(x.device)
    target=torch.cat([first,data[:,[f-1 for f in frames]].flatten(1)],1)
    b,m=x.shape
    eye=torch.eye(m,device=x.device,dtype=D)
    inc=(x.abs()+1.e-3)*2.e-6+1.e-8
    decay=torch.cat([prior,torch.zeros(m-80,device=x.device,dtype=D)])
    def fn(x):
        a=forward(x,kind,frames,size,steps)
        return torch.cat([x[:,:80]@E.T,a.flatten(1)],1)
    def crit(t,y):
        return (t-target).square().sum(-1)+reg*((y*decay).square().sum(-1))
    for _ in range(iters):
        u=fn(x)
        dz=(x[:,None,:]+eye*inc[:,None,:]).flatten(0,1)
        o=fn(dz).unflatten(0,(b,m))
        jac=(o-u[:,None])/inc[...,None]
        A=jac@jac.transpose(-1,-2)
        B=jac@(target-u)[...,None]
        S=reg*decay.square()
        jitter=2.e-11*A.diagonal(dim1=-1,dim2=-2)+S+1.e-12
        dx=torch.linalg.solve(A+torch.diag_embed(jitter),B-x[...,None]*S[:,None])[:,:,0]
        z=constrain(x+dx,kind)
        a=fn(z)
        update=crit(a,z)<crit(u,x)
        x=torch.where(update[:,None],z,x)
    return x
