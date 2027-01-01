"""H202. Analytic variable projection for a continuous linear symbol.
No trajectory identification or time label is used. The same exterior-only
fit provides held-out diagnostics, a covariance and joint correction.
"""
from functools import lru_cache
import torch,numpy as np
from . import engine197 as e
from .design80 import rms,ctr

D=torch.double
GAP=14
F=6
EPS=1.e-11
VIEW=("Full","Base","Late","All","Fixed","ZeroMean","Simple","Current","Shrink","Joint","Fast","State","Frozen","Power")
INFO=("age","level","pair","pilot","late","fit","width","velocity","symbol","cv","evidence",
      "sigma","extra","radius","shrink","align","innovation","adapt","norm","post","vx","vy","xx","yy","xy","reaction")
PICKS=(1,2,3,4,5,6,7,8)
CONFIG=((4,.26,False),(6,.138,False),(5,.17,True),(7,.152,True),(9,.077,True))
NAMES=tuple("Symbol"+str(i)+"_"+name for i in range(len(CONFIG))for name in VIEW)


@lru_cache(None)
def locations(dev,n,k):
    a,z,p,_,_=e.d.layout(n)
    ix0,ix=e.geom(dev,n,min(k,5),16)[:2]
    past=z[z[:,2]==1,:2]
    cells=e.d.short.l.array(14)[0]
    orig=a[p[z[:,2]==0],:2]
    xy=np.vstack([orig,past,cells[:,:2],e.d.short.l.CORE])
    freq=np.array([(i,j)for i in range(k+1)for j in range(-k,k+1)if i>0 or j>0])
    uv=freq*(2.*np.pi/n)
    phase=xy@uv.T
    def t(a):return torch.as_tensor(np.ascontiguousarray(a),device=dev)
    return (ix0,ix,t(uv),t((freq**2).sum(1).astype(float)),
            t(np.exp(1j*phase)),t(cells[:,2]+2))


def flow(z,w):
    dx,dy,c,vx,vy,reaction=z[:, :,None].unbind(1)
    x,y=w.T
    return reaction-(x*x*dx+y*y*dy+x*y*c)-1j*(x*vx+y*vy)


def matrix(y,r):
    # For a batch of symbols, spatial matrix y is complex at t=0.
    v=y[None]*r
    return torch.cat([v.real,-v.imag],-1)


def clip(z,iso):
    d=z[:,:2].clamp(.00001,65.)
    lim=1.97*d.prod(-1,True).sqrt()
    c=z[:,2:3].clamp(-lim,lim)
    v=z[:,3:5].clamp(-5.,5.)
    rate=z[:,5:6].clamp(-.35,.3)
    if iso:return torch.cat((d.mean(-1,True).expand(-1,2),z[:,2:]*0.),1)
    return torch.cat([d,c,v,rate],1)


def start(h,n,k,iso):
    ix0,ix,E,A,J,ramp,*_=e.geom(h.device,n,4,16)
    obs=h[:,ix].double()
    y=h[:,ix0].double()
    mid=obs[:,:2].mean(1)
    a=mid@torch.linalg.solve(A.T@A+1.e-6*torch.diag((.39*ramp).exp().square()),A.T).T
    xx,yy,xy,dx,dy,_,_=(a@J.transpose(-2,-1)).unbind(0)
    target=(obs[:,1]-obs[:,0])[...,None]
    if iso:
        col=xx+yy
        z=(col*target[...,0]).sum(-1)/(col.square().sum(-1)+1.e-16)
        beta=torch.stack((z,z,z*0.,z*0.,z*0.,z*0.),1)
    else:
        X=torch.stack([xx,yy,xy,-dx,-dy,mid],-1)
        R=torch.diag(X.new_tensor([1.,1.,1.,3.,3.,250.]))
        beta=torch.linalg.solve(X.transpose(1,2)@X+1.e-7*R,X.transpose(1,2)@target)[...,0]
    z=clip(beta,iso)
    return z,y,obs


def train_design(z,t,phi,w):
    step=torch.exp(flow(z,w)[:,None]*t[...,None])
    ac=matrix(phi,step)
    dc=torch.exp(z[:,5,None]*t)
    return torch.cat([dc[...,None],ac],-1)


def derivatives(z,t,w,a,mat):
    # The derivative with respect to the symbol, before projecting off
    # the initial Fourier coefficients. A constant term includes growth.
    x,y=w.T
    u=torch.stack([-x.square(),-y.square(),-x*y,0.*x,0.*x,torch.ones_like(x)],1)
    v=torch.stack([0.*x,0.*x,0.*x,-x,-y,0.*x],1)
    left,right=a[:,1:].chunk(2,1)
    real=left[...,None]*u-right[...,None]*v
    imag=right[...,None]*u+left[...,None]*v
    dc=a[:,:1,None]*a.new_tensor([0.,0.,0.,0.,0.,1.])
    coeff=torch.cat((dc,real,imag),1)
    return (mat@coeff)*t[...,None]


def solve_init(A,y,wgt):
    gram=A.transpose(1,2)@A
    G=gram+torch.diag_embed(wgt.expand(len(A),-1))
    L=torch.linalg.cholesky(G)
    v=torch.cholesky_solve(A.transpose(1,2)@y[...,None],L)[...,0]
    return v,L


def project_symbol(h,n,k,spec,iso):
    init,y0,obs=start(h,n,k,iso)
    _,_,w,freq,ph,dc=locations(h.device,n,k)
    phi0,past=ph[:36],ph[36:424]
    range0=torch.exp((spec*(freq-1.)).clamp_max(14.))
    # Only the scalar isotropic restriction assumes the zero-mean prior.
    base=torch.cat((range0.new_tensor([1.e8 if iso else 1.]),range0.square(),range0.square()))
    def build(steps):
        y=torch.cat((y0,obs[:,[j-1 for j in steps]].flatten(1)),1)
        t=torch.cat((y.new_zeros(36),y.new_tensor(steps).repeat_interleave(388)),0)
        pos=torch.cat((phi0,past.repeat(len(steps),1)))
        return y,t,pos
    z=init
    for steps,iters,l2 in [((1,2),3,1.e-5),((1,2,4,6,8),4,2.e-7),(PICKS,3,5.e-10 if not iso else 1.e-11)]:
        y,t,phi=build(steps)
        pen=l2*base+1.e-9
        best=y.new_full((len(y),),torch.inf)
        for i in range(iters+1):
            A=train_design(z,t,phi,w)
            a,L=solve_init(A,y,pen)
            r=y-(A@a[...,None])[...,0]
            objective=r.square().sum(1)+(a.square()*pen).sum(1)
            if i==0:
                saved_z=z
                saved_a=a

            ok=objective<best
            saved_z=torch.where(ok[:,None],z,saved_z)
            saved_a=torch.where(ok[:,None],a,saved_a)

            best=torch.minimum(best,objective)
            if i==iters:break
            B=derivatives(z,t,w,a,A)
            if iso:B=B[:,:,:2].sum(-1,True)
            H=A.transpose(-1,-2)@B
            corr=torch.cholesky_solve(H,L)
            C=B.transpose(-2,-1)@B-H.transpose(-2,-1)@corr
            R=C.diagonal(dim1=1,dim2=2).abs()*1.e-7+1.e-8
            g=B.transpose(-2,-1)@r[...,None]
            step=torch.linalg.solve(C+torch.diag_embed(R),g)[...,0]
            if iso:step=torch.cat((step,step,z[:,2:]*0.),-1)
            z=clip(z+step,iso)
        z=saved_z
    a=saved_a
    mat=train_design(z,t,phi,w)
    act=derivatives(z,t,w,a,mat)
    hold=t.new_tensor([9,10]).repeat_interleave(388)
    check=train_design(z,hold,past.repeat(2,1),w)
    err=(obs[:,8:10].flatten(1)-(check@a[...,None])[...,0])
    eps=rms(err).clamp_min(1.e-10)
    residual=y-(mat@a[...,None])[...,0]
    if iso:
        act=torch.cat((act[:,:,:2].sum(-1,True),act[:,:,1:]*0.),-1)
    tangent=torch.cat((mat,act),-1)
    T=tangent.transpose(-1,-2)@tangent
    b=tangent.transpose(-1,-2)@residual[...,None]
    scale=(eps/.32).square().clamp(1.e-14,1.e-2)
    prior=scale[:,None]*base
    prior=torch.cat((prior,scale[:,None]*y.new_tensor([.01,.01,.1,1.,1.,55.])),1)
    R=prior+T.diagonal(dim1=-2,dim2=-1)*1.e-11+1.e-10
    T=T+torch.diag_embed(R)
    v=b-torch.cat((prior[:,:a.size(1)]*a,torch.zeros_like(z)),1)[...,None]
    return z,a,T,v,eps,rms(residual),obs


def evalone(h,q,n,k=5,spec=.17,iso=False):
    z,a,T,v,sigma,noise,obs=project_symbol(h,n,k,spec,iso)
    b,m=q.shape[:2]
    dev=h.device
    ix0,ix,w,freq,phi,delay=locations(dev,n,k)
    sites,center=phi[424:499],phi[499:]
    oi,oj=e.keys(14,dev)[-2:]
    q=q.double()
    age=torch.arange(11,19,device=dev,dtype=D)
    clock=(age[:,None]+delay-2.).flatten()
    mat=train_design(z,clock,sites.repeat(8,1),w)
    value=(mat@a[...,None]).unflatten(1,(8,75))[...,0]
    resid=q[:,:,None]-value[:,None]
    step=q[...,oj]-q[...,oi]
    prev=q[...,oi[:9]]-q[...,:9]
    s=rms(obs.flatten(1)).clamp_min(EPS)
    den=rms(step).clamp_min(EPS)
    level=rms(resid)/s[:,None,None]
    pair=rms(resid[...,oj]-resid[...,oi])/den[...,None]
    pilot=rms(resid[...,oi[:9]]-resid[...,:9])/rms(prev).clamp_min(EPS)[...,None]
    obj=level+pair+.1*pilot
    win=obj.argmin(-1)
    it=torch.arange(b,device=dev)[:,None]
    iq=torch.arange(m,device=dev)[None,:]
    select=lambda x:x[it,win]
    gate=lambda x:x[it,iq,win]
    lag=gate(resid)
    def jac(M,t):
        a0=derivatives(z,t,w,a,M)
        if iso:a0=torch.cat((a0[:,:,:2].sum(-1,True),a0[:,:,1:]*0.),-1)
        return torch.cat([M,a0],-1)
    J=select(jac(mat,clock).unflatten(1,(8,75)))
    time=torch.arange(10,19,device=dev,dtype=D).repeat_interleave(16)
    cm=train_design(z,time,center.repeat(9,1),w)
    result=(cm@a[...,None])[...,0].unflatten(1,(9,16)).diff(dim=1)
    B=select(jac(cm,time).unflatten(1,(9,16)).diff(dim=1))
    pred=select(result)
    fit=gate(obj)
    L=torch.linalg.cholesky(T)
    solve=lambda x:torch.cholesky_solve(x,L[:,None])
    S=solve(J.transpose(-1,-2))
    innovation=J@S
    cross=B@S
    base=solve(v[:,None])
    delta=lag-(J@base)[...,0]
    mean=pred+(B@base)[...,0]
    eye=torch.eye(75,device=dev,dtype=D)
    cur=den.clamp_min(EPS)
    adapted=(sigma[:,None]/rms(lag).clamp_min(1.e-10)).square().clamp(.05,100.)
    def read(weight):
        gram=innovation+eye/weight
        d=torch.linalg.solve(gram,delta[...,None])
        return mean+(cross@d)[...,0]
    state=read(adapted[...,None,None])
    sharp=read(80.)
    regular=read(1.)
    late=read(12.)
    high=read(5000.)
    shrink=(1.+(fit/.60).square()).reciprocal()
    residual=lag-(J@base)[...,0]
    loc=torch.linalg.solve(innovation+eye/80.,residual[...,None])
    hold=rms((loc/torch.linalg.inv(innovation+eye/80.).diagonal(dim1=-2,dim2=-1)[...,None])[...,0])
    # Diagonal of the target covariance of the regularized initial state
    # and symbol, after query assimilation.
    cov=B@solve(B.transpose(-1,-2))-cross@torch.linalg.solve(innovation+eye/80.,cross.transpose(-2,-1))
    risk=cov.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(0.).sqrt()*sigma[:,None]
    limited=lambda y:ctr(y)*(.6*cur/rms(ctr(y))).clamp_max(1.)[...,None]+y.mean(-1,True)
    trust=(1.+(hold/den/.18).square()+(fit/.8).pow(4.)+(risk/den/.05).square()).reciprocal()
    primary=limited(sharp)*trust[...,None]
    y0=torch.stack((primary,pred,late,high,regular,limited(state),mean,limited(high),limited(regular)*shrink[...,None],
                    sharp,state,limited(late),limited(pred),limited(sharp)),2)
    spread=obj.sort(-1).values
    rep=lambda x:x[:,None].expand(-1,m)
    extra=rep(sigma/s)
    info=torch.stack((win.double()+11.,gate(level),gate(pair),gate(pilot),extra,rep(noise/s),
             rep(z[:,0]),rep(rms(z[:,3:5])),fit,hold/den,spread[...,1]-spread[...,0],rep(sigma),
             extra,risk,trust,rms(ctr(sharp)-ctr(mean)),den,adapted,rep(s),rms(lag),
             *[rep(v)for v in z[:,[3,4,0,1,2,5]].unbind(1)]),-1)
    assert y0.isfinite().all() and info.isfinite().all()
    return y0,info


@torch.no_grad()
def solve(h,q,n,batch=8):
    out=[]
    for u,y in zip(h.split(batch),q.split(batch)):
        views=[evalone(u,y,n,*c)for c in CONFIG]
        out.append((torch.cat([v[0]for v in views],2),torch.stack([v[1]for v in views],2)))
    return tuple(torch.cat(v)for v in zip(*out))
