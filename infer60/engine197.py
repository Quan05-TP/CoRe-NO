"""H197. Extend the closure using bounded residual fluxes and two local rates.
The functional basis is shared across all eight simulation conditions.
"""
import torch,numpy as np
from functools import lru_cache
from . import prepare188 as d
from .network80 import keys
from .design80 import ctr,rms
PI=np.pi
D=torch.float64
G=14
LAW=("Dx","Dy","Dxy","vx","vy","fx","fy","rho","adv","sin","cos","fx4","fy4","fx3","fy3","r1","r5")
PRIOR=[2.,2.,1.,1.,1.,1.,1.,.05,.005,.02,.02,.12,.12,.12,.12,.03,.02]
F=len(LAW)
ND=1.e-12


@lru_cache(None)
def geom(dev,n,k,size):
    a,z,p,_,_=d.layout(n)
    past=z[z[:,2]==1,:2]
    ix=np.stack([p[z[:,2]==j]for j in range(1,11)])
    assert all(np.array_equal(a[j,:2],past)for j in ix)
    ix0=p[z[:,2]==0]
    cells=d.short.l.array(G)[0]
    points=np.r_[past,cells[:,:2],d.short.l.CORE]
    base=np.asarray([(i,j)for i in range(k+1)for j in range(-k,k+1)if i>0 or j>0],float)
    unit=2.*PI/n
    w=base*unit
    def trig(m,zero=True):
        phase=m@w.T
        return np.c_[np.ones(len(m)) if zero else np.zeros(len(m)),np.cos(phase),-np.sin(phase)]
    E=trig(a[ix0,:2])
    A=trig(past)
    count=len(base)
    B=np.c_[np.zeros(len(A)),A[:,1+count:],-A[:,1:1+count]]
    x,y=np.r_[[[0.,0.]],w,w].T
    den=x*x+y*y
    J=np.stack((-A*x*x,-A*y*y,-A*x*y,B*x,B*y,B*y/np.maximum(den,ND),B*x/np.maximum(den,ND)))
    freq=np.r_[[[0.,0.]],base,base]
    ramp=(freq**2).sum(-1)
    f=unit*past.sum(1)
    angle=np.arange(size)*n/size
    pt=np.stack(np.meshgrid(angle,angle,indexing="ij"),-1)
    Z=trig(pt.reshape(-1,2)).T.copy()
    t=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=dev)
    modes=torch.fft.fftfreq(size,device=dev,dtype=D)*size
    x,y=torch.meshgrid(modes*unit,modes*unit,indexing="ij")
    rr=(x*x+y*y).clamp_min(1.e-10)
    U,V=[torch.exp(1j*t(u.astype(float))[:,None]*(modes*unit))for u in points.T]
    mask=((x.abs()<=unit*(size//3+.01))&(y.abs()<=unit*(size//3+.01)))
    dc=t(cells[:,2]+2)
    phi=unit*pt.sum(-1)
    forcing=t(np.stack((np.sin(phi),np.cos(phi))).reshape(2,-1))
    return (t(ix0),t(ix),t(E),t(A),t(J),t(ramp),t(np.stack((np.sin(f),np.cos(f)),1)),t(Z),
            x,y,rr,U,V,mask,dc,forcing)


def clamp(x,n):
    a=x[:,:-F].clamp(-6.,6.)
    c=x[:,-F:].clone()
    c[:,:2]=c[:,:2].clamp(.005,42.)
    limit=1.98*(c[:,0]*c[:,1]).sqrt()
    c[:,2]=c[:,2].clamp(-limit,limit)
    c[:,3:7]=c[:,3:7].clamp(-5.,5.)
    c[:,7]=c[:,7].clamp(-.3,.42)
    c[:,8]=c[:,8].clamp(-.11,.11)
    c[:,9:11]=c[:,9:11].clamp(-.25,.25)
    c[:,11:15]=c[:,11:15].clamp(-2.,2.)
    c[:,15:]=c[:,15:].clamp(-.3,.3)
    return torch.cat([a,c],1)


def initial(h,n,k,reg):
    ix0,ix,E,A,J,ramp,force,*_=geom(h.device,n,k,16)
    obs=h[:,ix].double()
    seed=h[:,ix0].double()
    # Fourier interpolation regularized by the frequency cone. The DC term is free.
    freq=(reg*(ramp-1.).clamp_min(0.)).clamp_max(14.).exp()
    M=torch.cat((E,A))
    start=torch.cat((seed,3.*obs[:,0]-3.*obs[:,1]+obs[:,2]),1)
    amp=start@torch.linalg.solve(M.T@M+1.e-5*torch.diag(freq.square()),M.T).T
    mid=.5*(obs[:,0]+obs[:,1])
    a=mid@torch.linalg.solve(A.T@A+1.e-5*torch.diag(freq.square()),A.T).T
    xx,yy,xy,dx,dy,v1,v2=(a@J.transpose(-2,-1)).unbind(0)
    s,c=force.T[:,None,:].expand(-1,len(h),-1)
    g=mid.square()
    r4=mid*g*(4.+.4*g)/(1.+.2*g).square()
    r3=g*(3.+.2*g)/(1.+.2*g).square()
    lib=torch.stack([xx,yy,xy,-dx,-dy,-mid*dx,-mid*dy,mid-mid**3,dx*v1-dy*v2,s,c,
                     -dx*r4,-dy*r4,-dx*r3,-dy*r3,mid,mid*g.square()/(1.+g)],-1)
    shrink=h.new_tensor(PRIOR,dtype=D)
    target=obs[:,1]-obs[:,0]
    m=lib*shrink
    beta=torch.linalg.solve(m.transpose(-2,-1)@m+torch.eye(F,dtype=D,device=h.device)*1.e-4,
                            m.transpose(-2,-1)@target[...,None])[...,0]*shrink
    x=clamp(torch.cat((amp,beta),1),n)
    return x,seed,obs,freq


def rollout(x,n,k,size,sub,steps,stop=0):
    _,_,_,_,_,_,_,Z,X,Y,R,U,V,mask,dc,force=geom(x.device,n,k,size)
    u=(x[:,:-F]@Z).reshape(-1,size,size).clamp(-8.,8.)
    dx,dy,cross,vx,vy,fx,fy,rho,adv,s,c,ax,ay,bx,by,r1,r5=x[:,-F:,None,None].unbind(1)
    sym=-(dx*X**2+dy*Y**2+cross*X*Y)-1j*(vx*X+vy*Y)
    dt=1./sub
    half=torch.exp(.5*dt*sym)
    src=(x[:,-F+9:-F+11]@force).reshape_as(u)
    term=-.5j*(fx*X+fy*Y)
    t4=-1j*(ax*X+ay*Y)
    t3=-1j*(bx*X+by*Y)
    ft=torch.fft.fft2
    inv=lambda v:torch.fft.ifft2(v).real
    grad=torch.stack((X,Y,Y/R,X/R),0)*1j
    # Diffusion/drift split around the second-order nonlinear step.
    def rhs(u,f):
        u=u.clamp(-9.,9.)
        a,b,c,e=inv(f[:,None]*grad).unbind(1)
        h=u.square()
        w=h/(1.+.2*h)
        flux=term*ft(h)+t4*ft(w*h)+t3*ft(w*u)
        g=adv*(a*c-b*e)+rho*(u-u*h)+src+r1*u+r5*u*h.square()/(1.+h)
        return (flux+ft(g))*mask
    f=ft(u)
    values=[]
    for j in range(1,max(steps)+1):
        for _ in range(sub):
            a=f*half
            q=rhs(inv(a),a)
            m=a+.5*dt*q
            b=(a+dt*rhs(inv(m),m))*half
            f=ft(inv(b).clamp(-8.,8.))
        if j in steps:
            last=388 if stop else len(U)
            values.append(((U[:last]@f)*V[:last]).sum(-1).real/(size*size))
    return torch.stack(values,1)


def linearize(fn,x,scale=2.e-6):
    b,p=x.shape
    w=x.abs().add(.01)*scale
    eye=torch.eye(p,device=x.device,dtype=D)
    z=(x[:,None,:]+eye*w[:,None]).flatten(0,1)
    val=fn(x)
    x1=fn(z).unflatten(0,(b,p))
    u=(x1-val[:,None])/w.view(b,p,*([1]*(val.ndim-1)))
    return val,u.movedim(1,-1)


def factor(G,b,p):
    # Solve via Schur elimination and retain the conditional operator matrix.
    U=G[:,:p,:p]
    V=G[:,:p,p:]
    v=b[:,:p]
    sol=torch.linalg.solve(U,torch.cat((V,v),-1))
    R,h=sol[:,:,:F],sol[:,:,F:]
    C=G[:,p:,p:]-V.transpose(1,2)@R
    C=.5*(C+C.transpose(1,2))
    d=b[:,p:]-V.transpose(1,2)@h
    beta=torch.linalg.solve(C,d)
    return torch.cat([h-R@beta,beta],1),C,R,h,d

def refine(x,n,k,freq,first,obs,steps,grid,sub,reg,iters,alpha,split=True):
    E=geom(x.device,n,k,grid)[2]
    p=x.size(1)-F
    y=torch.cat([first,obs[:,[t-1 for t in steps]].flatten(1)],1)
    strength=x.new_tensor(PRIOR)
    def measure(z):
        z1=rollout(z,n,k,grid,sub,steps,1)
        return torch.cat([z[:,:p]@E.T,z1.flatten(1)],1)
    penalty=torch.cat((reg*freq.square(),alpha/strength.square()))
    def objective(y1,v):return (y-y1).square().sum(1)+(v.square()*penalty).sum(1)
    resid=None
    for i in range(iters):
        a,H=linearize(measure,x)
        error=y-a
        normal=H.transpose(1,2)@H
        ridge=penalty+1.e-9*normal.diagonal(dim1=1,dim2=2)+1.e-10
        G=normal+torch.diag_embed(ridge)
        b=H.transpose(1,2)@error[...,None]-(x*penalty)[...,None]
        if split:direction=factor(G,b,p)[0]
        else:direction=torch.linalg.solve(G,b)
        if i==0:
            diff=(G@direction-b).abs().amax((1,2))/(b.abs().amax((1,2))+1.e-6)
            resid=diff
        before=objective(a,x)
        for length in (1.,.25):
            z=clamp(x+direction[...,0]*length,n)
            after=objective(measure(z),z)
            use=after<before
            x=torch.where(use[:,None],z,x)
            before=torch.minimum(before,after)
            direction=direction.masked_fill(use[:,None,None],0.)
    return x,resid


def fit(x,n,k,freq,first,obs,grid,sub,reg,alpha=1.e-6):
    errs=[]
    for steps,size,jobs,pen,iters,reg0 in (((1,2),16,2,5.e-6,4,.0001),
                           ((1,2,3,4),24,2,3.e-7,3,1.e-5),
                           ((1,2,4,6,8),grid,sub,reg,5,alpha)):
        x,r=refine(x,n,k,freq,first,obs,steps,size,jobs,pen,iters,reg0)
        errs.append(r)
    return x,torch.stack(errs,1).amax(1)


VIEW=("Projected","Joint","Rollout","Fixed","FrozenLaw","FrozenState","Sharp","Guarded",
      "ClockFree","Opposite","Null","Residual","Profile","Thin","Center","Weighted","Safe","High","Clean")
INFO=("age","held","level","delta","probe","risk","trust","clock_margin","scale","schur","mismatch",
      "noise","free_energy","inflation","gain","unseen","entropy","retained",*LAW)


def posterior(x,obs,q,n,k,freq,grid,sub,check):
    b,p=x.size(0),x.size(1)-F
    step=(1,2,4,6,8,9,10,11,12,13,14,15,16,17,18)
    fn=lambda z:rollout(z,n,k,grid,sub,step)
    val,J=linearize(fn,x)
    m=q.size(1)
    dev=x.device
    oi,oj=keys(14,dev)[-2:]
    def unpack(a):
        h=a[:,:7,:388]
        cells=a[:,5:,388:463]
        ds=a[:,7:,463:]-a[:,6:-1,463:]
        pos=geom(dev,n,k,grid)[14]
        f=torch.stack([cells[:,:-2],cells[:,1:-1],cells[:,2:]],3)
        fields=f[:,:,torch.arange(75,device=dev),pos]
        return h,fields,ds
    fit,packet,out=unpack(val)
    H,A,B=unpack(J)
    target=obs[:,[0,1,3,5,7,8,9]]
    w=rms(target.flatten(1)).clamp_min(1.e-8)
    late=rms((target-fit)[:,-2:].flatten(1)).clamp_min(1.e-9)
    held=late/w
    q=q.double()
    uq=q[:,:,oj]-q[:,:,oi]
    half=q[:,:,oi[:9]]-q[:,:,:9]
    E=q[:,:,None]-packet[:,None]
    level=rms(E)/w[:,None,None]
    delta=rms(E[:,:,:,oj]-E[:,:,:,oi])/rms(uq).clamp_min(1.e-8)[...,None]
    probe=rms(E[:,:,:,oi[:9]]-E[:,:,:,:9])/rms(half).clamp_min(1.e-8)[...,None]
    age=level+.50*delta+.12*probe
    order,ids=age.sort(-1)
    use=ids[...,0]
    ix=torch.arange(b,device=dev)[:,None]
    get=lambda v:v[ix,use]
    val=get(out)
    obs0=get(packet)
    D0=q-obs0
    A=get(A)
    B=get(B)
    prior=H.flatten(1,2)
    de=(target-fit).flatten(1)
    lag=rms(D0)
    gate=lambda z:z.gather(2,use[...,None])[...,0]
    mismatch=gate(delta)+.2*gate(probe)+gate(level)+held[:,None]
    # Estimate measurement floor from the relative innovation in differences.
    noise=rms(torch.cat((D0[:,:,oj]-D0[:,:,oi],D0[:,:,oi[:9]]-D0[:,:,:9]),-1))/1.4142
    weight=(late[:,None]/noise.clamp_min(1.e-9)).square().clamp(.0001,250.)
    initial=torch.cat((freq,torch.zeros(F,dtype=D,device=dev)))
    rate=x.new_tensor(PRIOR)
    shrink=torch.cat((torch.zeros(p,dtype=D,device=dev),rate.reciprocal()))
    def normal(z,e):
        return z.transpose(-2,-1)@z,z.transpose(-2,-1)@e[...,None]
    P,v0=normal(prior,de)
    D1,u=normal(A,D0)
    C,direction=normal(A[:,:,oj]-A[:,:,oi],D0[:,:,oj]-D0[:,:,oi])
    diag=P.diagonal(dim1=1,dim2=2)[:,None]*1.e-9+1.e-11
    # Obtain several updates from the same linearization. The unprojected
    # joint solve has no privileged access to synthetic parameters.
    ext=lambda a:a[...,None,None]
    def objective(weight,velocity,shrinkage,penalty):
        R=diag+shrinkage*initial.square()+penalty*shrink.square()
        G=P[:,None]+weight*D1+velocity*C+torch.diag_embed(R)
        v=v0[:,None]+weight*u+velocity*direction
        v=v-(x[:,None]*(shrinkage*initial.square()+penalty*shrink.square()))[...,None]
        return G,v
    scale=(late/.30).square().clamp(5.e-12,1.e-2)[:,None,None]
    lam=(late*1.2).square().clamp(1.e-10,.02)[:,None,None]
    G,v=objective(ext(weight),.12*ext(weight),scale,lam)
    flat=lambda u:u.flatten(0,1)
    disp,S,Z,h,l=factor(flat(G),flat(v),p)
    direct=torch.linalg.solve(flat(G),flat(v))
    schur=(flat(B)@(disp-direct)).abs().flatten(1).amax(1).view(b,m)
    gain=flat(B)[:,:,p:]-flat(B)[:,:,:p]@Z
    # Any initial-mode compensation has already been subtracted from gain.
    eig,V=torch.linalg.eigh(S*rate[None,:,None]*rate[None,None,:])
    coef=(V.transpose(1,2)@(rate[None,:,None]*l))
    amp=coef[...,0]/eig.clamp_min(1.e-15)
    pred=gain@(rate[None,:,None]*V)
    risk_axis=rms(pred.transpose(1,2))
    tau=late[:,None].expand(b,m).flatten().clamp_min(1.e-10)
    ratio=amp.square()*eig.clamp_min(1.e-15)/tau[:,None].square()
    stop=risk_axis*tau[:,None]/eig.clamp_min(1.e-15).sqrt()
    relative=rms(flat(val))[:,None].clamp_min(1.e-10)
    protect=(ratio/(ratio+1.+(stop/relative).square())).clamp(0.,1.)
    comp=flat(B)[:,:,:p]@h
    project=lambda mult:(comp+(pred@(mult*amp)[...,None]))[...,0].view(b,m,16)
    coupled=project(protect)
    joint=project(torch.ones_like(protect))
    projected=val+coupled
    risk=(stop.square().sum(1)).sqrt().view(b,m)
    no_law=comp[...,0].view(b,m,16)
    no_state=(B[:,:,:,p:]@torch.linalg.solve(G[:,:,p:,p:],v[:,:,p:,:]))[...,0]
    def add(*args):
        Q,r=objective(*args)
        return (B@torch.linalg.solve(Q,r))[...,0]
    fixed=add(1.,0.,1.e-12,1.e-9)
    sharp=add(150.,12.,scale,lam*.1)
    long=add(.0,.0,scale,lam)
    postres=D0-(A@disp.reshape(b,m,p+F,1))[...,0]
    after=rms(postres)/lag.clamp_min(1.e-9)
    growth=rms(coupled)/rms(val).clamp_min(1.e-10)
    trust=(1.+(mismatch/.35)**2+(growth/.5)**2).reciprocal()
    gate0=(1.+(mismatch/.35)**2).reciprocal()
    meanval=uq.mean(-1,True).expand(-1,-1,16)
    dep=lambda z:meanval+(z-meanval)*gate0[...,None]
    weighted=add(50.,20.,scale*.03,lam*.1)
    high=add(100.,100.,1.e-7,1.e-6)
    clean=add(100.,10.,5.e-10,1.e-10)
    bound=.7*rms(uq)[...,None]
    restrict=lambda v:v*(bound/rms(v)[...,None]).clamp_max(1.)
    smart=val+restrict(weighted)
    safe=dep(smart)
    views=[projected,val+joint,val,val+fixed,val+no_law,val+no_state,val+sharp,
           dep(val+coupled*trust[...,None]),out[:,0,None].expand_as(val),-projected,
           meanval,val+long,val+project(protect.sqrt()),val+project(protect>.5),val+coupled.mean(-1,True),smart,safe,val+high,val+clean]
    info=torch.stack([use.double()+11.,held[:,None].expand_as(use),gate(level),gate(delta),gate(probe),
          risk,trust,order[...,1]-order[...,0],w[:,None].expand_as(use),schur,mismatch,noise,
          lag,growth,after,check[:,None].expand_as(use),rms(stop).view(b,m),protect.mean(1).view(b,m),
          *[c[:,None].expand_as(use)for c in x[:,-F:].unbind(1)]],-1)
    y=torch.stack(views,2)
    assert y.isfinite().all() and info.isfinite().all()
    return y,info


@torch.no_grad()
def solve(h,q,n,k=5,reg=.17,grid=48,sub=4,alpha=1.e-6,batch=8):
    out=[]
    for a,b in zip(h.split(batch),q.split(batch)):
        x,first,obs,freq=initial(a,n,k,reg)
        x,check=fit(x,n,k,freq,first,obs,grid,sub,5.e-8,alpha)
        out.append(posterior(x,obs,b,n,k,freq,grid,sub,check))
    return tuple(torch.cat(v)for v in zip(*out))
