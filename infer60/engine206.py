"""H206. Multi-resolution response inference by exterior predictive likelihood.

The current packet is withheld while fitting the historical state.
Each candidate then predicts its own leave-location-out packet error.
"""
import torch,numpy as np
from . import engine197 as e,wide184 as old
from .design80 import rms,ctr
from functools import lru_cache
D=torch.double
EPS=1.e-15
KIND=4
LABELS=("isotropic","reaction","scalar_flux","curl")
VIEW=("PRESS","Raw","Prior","Soft","Loose","Tight","Hold","FixedAge","TimeOnly","Strong",
      "Fast","Global","Regular","Cautious","Minimax","NearlyExact","SoftRaw",
      "History","NoInstant","PlainClock","Confident","NoMean","Zero","Fixed","Moment","Current",
      "High","Small","NoSelect","Equal","Diagnostic","Partial")
INFO=("age","hold","pair","level","pilot","cv","cv_level","cv_pair","support","spread","prior",
      "width","family","rate","mismatch","diffusivity","external","uncert","norm","energy","fit","error","amp",
      "trace","confidence","speed","alternatives","posterior","signal","move","cost","shape")


@lru_cache(None)
def geom(dev,n,k,size):
    g=e.geom(dev,n,k,size)
    # The zero-frequency mode stays absent from the initial field.
    return (g[7][1:],g[8],g[9],g[8].square()+g[9].square(),g[13],g[-1].view(2,size,size),g[11],g[12])


def evolve(x,n,k,kind,steps,size,sub,exterior=True):
    t=geom(x.device,n,k,size)
    k0=t[0].size(0)
    u=(x[:,:k0]@t[0]).reshape(-1,size,size)
    z=x[:,k0:]
    frames=[]
    for j in range(1,max(steps)+1):
        u=old.advance(u,z,kind,sub,t)
        if j in steps:frames.append(old.project(u,t,slice(0,388)if exterior else slice(None)))
    return torch.stack(frames,1)


def limit(x,k,kind):
    p=(2*k+1)**2-1
    u=x[:,:p].clamp(-12.,12.)
    c=x[:,p:].clone()
    c[:,0].clamp_(.0001,60.)
    if kind==1:c[:,1].clamp_(-.005,.42)
    if kind==2:c[:,1].clamp_(.0001,5.)
    if kind==3:
        c[:,1].clamp_(-.1,.1)
        c[:,2:].clamp_(-.08,.08)
    return torch.cat((u,c),1)


def initialize(h,n,k,prior):
    ix0,ix,E,A,J,ramp,force,*_=e.geom(h.device,n,k,24)
    E=E[:,1:]
    A=A[:,1:]
    J=J[:,:,1:]
    first=h[:,ix0].double()
    data=h[:,ix].double()
    freq=(prior*(ramp[1:]-1.)).clamp_max(14.).exp()
    v=torch.cat([first,3*data[:,0]-3*data[:,1]+data[:,2]],1)
    M=torch.cat([E,A],0)
    Y=data[:,1]-data[:,0]
    mid=data[:,:2].mean(1)
    def project(H,reg):return torch.linalg.solve(H.T@H+torch.diag(freq.square()*reg+1.e-9),H.T)
    init=v@project(M,2.e-4).T
    amp=mid@project(A,1.e-4).T
    xx,yy,xy,dx,dy,u,w=(amp@J.transpose(-1,-2)).unbind(0)
    s,c=force.T[:,None,:].expand(-1,len(h),-1)
    mat=torch.stack((xx+yy,mid-mid**3,-mid*(dx+dy),u*dx-w*dy,s,c),-1)
    errors=[]
    coeff=[]
    for j,ids in enumerate(((0,),(0,1),(0,2),(0,3,4,5))):
        X=mat[:,:,ids]
        beta=torch.linalg.solve(X.transpose(-2,-1)@X+torch.eye(len(ids),device=h.device,dtype=D)*1.e-8,
                                 X.transpose(-2,-1)@Y[...,None])[...,0]
        trial=limit(torch.cat((init,beta),1),k,j)
        err=Y-(X@trial[:,-len(ids):,None])[...,0]
        errors.append(rms(err)/rms(Y).clamp_min(EPS)+(.0,.009,.009,.014)[j])
        coeff.append(trial)
    return first,data,torch.stack(errors,1),coeff,freq


def update(x,n,k,kind,first,data,penalty,steps,size,sub,iters,reg):
    E=e.geom(x.device,n,k,size)[2][:,1:]
    p=E.size(1)
    y=torch.cat([first,data[:,[i-1 for i in steps]].flatten(1)],1)
    def fn(z):return torch.cat((z[:,:p]@E.T,evolve(z,n,k,kind,steps,size,sub).flatten(1)),1)
    ridge=penalty*reg
    def energy(z,out):return ((y-out)**2).sum(1)+(ridge*z.square()).sum(1)
    for j in range(iters):
        out,H=e.linearize(fn,x,1.e-6)
        G=H.transpose(1,2)@H
        R=G.diagonal(dim1=-2,dim2=-1)*2.e-10+ridge+1.e-10
        rhs=(H.transpose(1,2)@(y-out)[...,None])[...,0]-ridge*x
        dx=torch.linalg.solve(G+torch.diag_embed(R),rhs[...,None])[...,0]
        f0=energy(x,out)
        z=limit(x+dx,k,kind)
        f1=energy(z,fn(z))
        ok=f1<f0
        j0=~ok
        x=torch.where(ok[:,None],z,x)
        if j0.any():
            zz=limit(x+.2*dx,k,kind)
            f2=energy(zz,fn(zz))
            x=torch.where((j0&(f2<f0))[:,None],zz,x)
    return x


def refine(z,n,k,kind,first,data,freq,mode):
    P=len(freq)
    reg=torch.cat([freq.square(),z.new_zeros(z.shape[1]-P)])
    if kind==2:
        plan=(((1,2),24,5,4,2.e-5),((1,2,3),40,10,3,1.e-6),
              ((1,2,4),64,22,3,5.e-8))
        if mode:plan=plan+(((1,2),128,-1,2,1.e-8),)
        size,sub=(128,-1)if mode else(64,22)
    else:
        size,sub=((32,1),(64,2),(64,12),(48,8))[kind]
        jobs=(1,2,6,3)[kind]
        plan=(((1,2),24,jobs,3,1.e-5),((1,2,4,6),32,jobs,4,1.e-7),
              ((1,2,4,6,8),size,sub,4,2.e-9))
    for steps,r,jobs,iters,c in plan:z=update(z,n,k,kind,first,data,reg,steps,r,jobs,iters,c)
    return z,reg,size,sub


def response(x,q,n,k,kind,first,data,penalty,size,sub,fit):
    dev=x.device
    batch,m=q.shape[:2]
    dim=x.size(1)
    E=e.geom(dev,n,k,size)[2][:,1:]
    p=E.size(1)
    t=(1,2,4,6,8,9,10,11,12,13,14,15,16,17,18)
    def call(z):return evolve(z,n,k,kind,t,size,sub,False)
    v,J=e.linearize(call,x,8.e-7)
    def pack(v):
        a=v[:,5:,388:463]
        ids=e.geom(dev,n,k,size)[14]
        z=torch.stack((a[:,:-2],a[:,1:-1],a[:,2:]),3)
        return v[:,:7,:388].flatten(1,2),z[:,:,torch.arange(75,device=dev),ids],v[:,7:,463:]-v[:,6:-1,463:]
    f,query,out=pack(v)
    H,A,B=pack(J)
    E=torch.nn.functional.pad(E,(0,dim-p))
    hist=torch.cat([E[None].expand(batch,-1,-1),H],1)
    target=data[:,[0,1,3,5,7,8,9]].flatten(1)
    de=torch.cat((first-x@E.T,target-f),1)
    scale=rms(target).clamp_min(1.e-8)
    late=rms(de[:,-776:]).clamp_min(1.e-9)
    sigma=(late+.1*rms(de)).clamp_min(1.e-8)
    floor=(sigma/.32).square().clamp(1.e-13,.01)
    G=hist.transpose(1,2)@hist
    ridge=G.diagonal(dim1=1,dim2=2)*2.e-10+1.e-10+penalty*floor[:,None]
    L=torch.linalg.cholesky(G+torch.diag_embed(ridge))
    rhs=(hist.transpose(1,2)@de[...,None])[...,0]-x*penalty*floor[:,None]
    dx=torch.cholesky_solve(rhs[...,None],L)
    a=query+(A@dx[:,None])[...,0]
    c=out+(B@dx[:,None])[...,0]
    V=torch.cholesky_solve(A.transpose(-1,-2),L[:,None])
    cov=A@V
    gain=B@V
    def residual(z):return q[:,:,None]-z[:,None]
    oldres=residual(query)
    res=residual(a)
    ii,jj=e.keys(14,dev)[-2:]
    step=q[:,:,jj]-q[:,:,ii]
    power=rms(step).clamp_min(1.e-8)
    norm=rms(q).clamp_min(1.e-7)
    pilot=q[:,:,ii[:9]]-q[:,:,:9]
    dx0=rms(pilot).clamp_min(1.e-8)
    def measure(res):
        level=rms(res)/norm[...,None]
        pair=rms(res[...,jj]-res[...,ii])/power[...,None]
        hist=rms(res[...,ii[:9]]-res[...,:9])/dx0[...,None]
        return level,pair,hist
    level,pair,probe=measure(oldres)
    raw=level+pair+.15*probe
    eye=torch.eye(75,device=dev,dtype=D)
    # Each pair and the third reading at the first nine locations are held
    # out together using an exact inverse block deleted-residual formula.
    def location_errors(r,T):
        prec=torch.linalg.inv(T)
        rhs=(prec[:,None]@r[...,None])[...,0]
        out=torch.zeros_like(r)
        for ids in (torch.stack([ii[:9],jj[:9],torch.arange(9,device=dev)],1),
                    torch.stack([ii[9:],jj[9:]],1)):
            block=prec[:,:,ids[:,:,None],ids[:,None,:]]
            leave=torch.linalg.solve(block[:,None],rhs[...,ids][...,None])[...,0]
            out[...,ids]=leave
        return out
    def read(w):
        Q=cov+eye/w
        weight=torch.linalg.solve(Q,res.transpose(1,2).transpose(-1,-2))
        add=(gain@weight).transpose(-1,-2).transpose(1,2)
        return c[:,None]+add
    v1=read(1.)
    v2=read(80.)
    v3=read(6000.)
    v4=read(.04)
    r=location_errors(res,cov+eye/80.)
    a0,b0,c0=measure(r)
    cost=a0+b0+.15*c0
    leverage=torch.linalg.solve(cov+eye/80.,gain.transpose(-2,-1))
    Y=B@torch.cholesky_solve(B.transpose(-2,-1),L[:,None])-gain@leverage
    risk=Y.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(0.).sqrt()*sigma[:,None]
    mark=cost+.08*raw+.35*risk[:,None]/power[...,None]
    ix=torch.arange(batch,device=dev)[:,None]
    iq=torch.arange(m,device=dev)[None]
    best=mark.argmin(-1)
    early=raw.argmin(-1)
    grab=lambda z:z[ix,iq,best]
    time=lambda z:z[ix,best]
    pick=lambda z:z[ix,iq,early]
    beta=mark.clamp_min(1.e-9).pow(-3.)
    beta=beta/beta.sum(-1,True)
    soft=(v2*beta[...,None]).sum(-2)
    minidx=cost.argmin(-1)
    sharp=grab(v3)
    point=grab(v2)
    r0=grab(mark)
    clamp=lambda v:ctr(v)*(.65*power/rms(ctr(v))).clamp_max(1.)[...,None]+v.mean(-1,True)
    trust=(1.+(r0/.52)**2+(time(risk)/power/.09)**2).reciprocal()
    shrink=clamp(point)*trust[...,None]
    cluster=(v2-v2.mean(-2,True)).square().mean((-2,-1)).sqrt()
    base=time(c)
    old=time(out)
    post=grab(cost)
    # A conditional decision between two intensities of assimilation.
    coeff=(1.+(time(risk)/(.02*power))**2).reciprocal()
    adapt=coeff[...,None]*sharp+(1.-coeff[...,None])*point
    mid=(adapt+soft)*.5
    fix=lambda z:z[:,:,0]
    candidates=[shrink,old,base,soft,grab(v4),point,grab(v1),fix(v2),pick(v2),sharp,v2[ix,iq,minidx],
                (point+sharp)*.5,clamp(grab(v1)),clamp(point)*trust.square()[...,None],clamp(mid),adapt,
                clamp(soft),out[ix,early],c[ix,early],pick(v1),clamp(sharp)*trust[...,None],ctr(point),point*0.,
                pick(v3),clamp(mid)*trust[...,None],clamp(sharp),pick(v4),clamp(grab(v4)),clamp(pick(v2)),
                .5*(base+point),clamp(pick(v1)),clamp(base)]
    rep=lambda a:a[:,None].expand(-1,m)
    info=torch.stack((best.double()+11.,rep(late/scale),grab(pair),grab(level),grab(probe),post,grab(a0),grab(b0),
       time(risk),cluster,grab(raw),rep(floor),rep(fit*0.+kind),rep(x[:,p+1]if kind else x[:,p]*0.),r0,
       rep(x[:,p]),power,time(risk)/power,norm,rms(ctr(point)),rep(fit),rep(rms(de)/scale),rep(rms(x[:,:p])),
       rep(rms(dx[...,0])),trust,early.double()+11.,(beta>.1).sum(-1),post,rms(step),rms(base-point),
       grab(mark),rms(point)),-1)
    y=torch.stack(candidates,2)
    assert y.shape[2]==len(VIEW) and y.isfinite().all()and info.isfinite().all()
    return y,info


@torch.no_grad()
def solve(h,q,n,k=6,spec=.17,mode=0,batch=8):
    first,data,loss,ch,freq=initialize(h,n,k,spec)
    win=loss.argmin(-1)
    z=h.new_zeros(len(h),q.size(1),len(VIEW),16,dtype=D)
    t=z.new_zeros(len(h),q.size(1),len(INFO))
    for kind in range(KIND):
        for i in (win==kind).nonzero().flatten().split(3 if kind==2 else batch):
            if not i.numel():continue
            x,pen,size,sub=refine(ch[kind][i],n,k,kind,first[i],data[i],freq,mode)
            y,a=response(x,q[i].double(),n,k,kind,first[i],data[i],pen,size,sub,loss[i,kind])
            z[i],t[i]=y,a
    return z,t
