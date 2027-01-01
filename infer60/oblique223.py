"""H223. Oblique scalar transport with independent spatial rates.

A spatial oscillation model for initial data is fitted with no simulator
state, coefficient, label, sample identifier, or known age as input.
"""
import torch,numpy as np
from functools import lru_cache
from . import engine197 as e
from .design80 import rms,ctr
D=torch.double
EPS=1.e-10
STEPS=(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18)
VIEW=("Correct","Fine","Forecast","Strong","Mid","Prior","Step","Shrink","Clock","Scale","Hold","Attenuate")
INFO=("age","hold","prior","pair","cv","pilot","level","uncert","adjust","rho","vx","vy","fit","early","mass","spread",
      "likelihood","exterior","filter","condition","spacing","gap","mode","active")


@lru_cache(None)
def geometry(dev,n,count,period,grid):
    g=e.geom(dev,n,3,16)
    ix0,ix=g[:2]
    a,z,ids,_,_=e.d.layout(n)
    old=a[ix0.cpu().numpy(),:2]
    past=z[z[:,2]==1,:2]
    tt=e.d.short.l.array(14)[0]
    coords=np.vstack((old,past,tt[:,:2],e.d.short.l.CORE))
    pos=torch.tensor(coords,device=dev,dtype=D)
    # The exterior evidence selects the common candidate wave geometry,
    # including a small period perturbation. No lookup by dataset name.
    modes=[(i,j)for i in range(count+1)for j in range(-count,count+1)if i or j>0]
    k=torch.tensor(modes,device=dev,dtype=D)*(2.*np.pi/(n-period))
    def waves(coords):
        phase=coords@k.T
        return torch.cat((phase.cos(),phase.sin()),-1)
    axis=torch.arange(grid,device=dev,dtype=D)*n/grid-n/2.
    pos_grid=torch.cartesian_prod(axis,axis)
    b=waves(pos_grid).T.contiguous()
    X=torch.fft.fftfreq(grid,device=dev,dtype=D)*(2.*np.pi*grid/n)
    u,v=torch.meshgrid(X,X,indexing="ij")
    mask=(u.abs()<=2.*np.pi*grid*.34/n)&(v.abs()<=2.*np.pi*grid*.34/n)
    indices=((pos+n/2.)*(grid/n)).round().long()
    sel=indices[:,0]*grid+indices[:,1]
    A=waves(pos)
    past_wave=A[36:424]
    sn,cs=past_wave.chunk(2,-1)
    der=torch.cat((-cs,sn),1)
    g=torch.stack((-past_wave*k.square().sum(-1).repeat(2),*(der*f.repeat(2)for f in k.T)),0)
    return A,b,g,ix0,ix,sel,u,v,mask,(k.square().sum(-1).repeat(2).sqrt()*(n/(2.*np.pi))),e.geom(dev,n,3,16)[14]


def basis(h,n,period,k=3):
    A,b,J,ix0,ix,*tail=geometry(h.device,n,k,period,n)
    obs=h[:,ix].double()
    y=h[:,ix0].double()
    first=obs[:,0]
    H=A[36:424]
    p=H.size(1)
    I=torch.eye(p,device=h.device,dtype=D)
    solve=lambda M,g:torch.linalg.solve(M.T@M+I*g,M.T)
    early=3.*first-3.*obs[:,1]+obs[:,2]
    init=torch.cat((y,early),-1)@solve(A[:424],1.e-6).T
    amp=.5*(obs[:,0]+obs[:,1])@solve(H,1.e-6).T
    x=amp@H.T
    L,dx,dy=(amp@J.mT).unbind(0)
    f=(obs[:,1]-obs[:,0])
    W=torch.stack((L,-x*dx,-x*dy),-1)
    pars=torch.linalg.solve(W.mT@W+I[:3,:3]*1.e-9,W.mT@f[...,None])[...,0]
    pars=limit(pars)
    slope=rms(f-(W@pars[...,None])[...,0])/rms(f).clamp_min(1.e-8)
    mismatch=rms(first-first@solve(H,1.e-6).T@H.T)/rms(first).clamp_min(1.e-8)
    # A period offset is only accepted if it makes the first field
    # substantially more consistent. The initial design remains general.
    check=rms(y-init@A[:36].T)/rms(y).clamp_min(1.e-8)
    merit=mismatch+check+.05*slope
    return init,pars,slope,merit,y,obs


def limit(x):return torch.cat((x[:,:1].clamp(.001,30.),x[:,1:].clamp(-3.,3.)),1)


def forward(x,n,period,k,steps,sub,refine):
    grid=n
    A,B,J,i0,ix,sel,X,Y,mask,rad,delay=geometry(x.device,n,k,period,grid)
    coeff=x[:,:-3]
    a,b,c=x[:,-3:,None,None].unbind(1)
    spectrum=-(X.square()+Y.square())
    dt=1./sub
    kernel=torch.exp(spectrum*a*(.5*dt))
    fft=torch.fft.fft2
    inv=lambda y:torch.fft.ifft2(y).real
    cut=mask if not refine else ((X.abs()<2.8)&(Y.abs()<2.8))
    flow=-.5j*(X*b+Y*c)
    dx=1j*X
    dy=1j*Y
    # A fitted advection coefficient predicts the leading grid-dependent
    # viscosity as well. Implicit discretization mismatch is a nuisance.
    def rate(f):
        u=inv(f).clamp(-5.,5.)
        v=flow*fft(u.square())
        if refine and period>0:
            grad=inv(-f*(b*X.square()+c*Y.square()))
            v=v+fft(u*grad*(period*.5))
        return v*cut
    u=coeff@B
    rows=[coeff@A[:36].T]
    f=fft(u.view(-1,grid,grid))
    vals=[]
    for it in range(1,max(steps)+1):
        for _ in range(sub):
            v=kernel*f
            f=kernel*(v+dt*rate(v+rate(v)*(.5*dt)))
            f=fft(inv(f).clamp(-5.,5.))
        if it in steps:
            vals.append(inv(f).flatten(1)[:,sel[36:]])
    return rows[0],torch.stack(vals,1)


def solve_group(h,q,n,k,period,first,init,slope,pars,obs):
    b=len(h)
    m=q.shape[1]
    x=torch.cat((init,pars),1)
    dev=x.device
    *_,freq,delay=geometry(dev,n,k,period,n)
    penalty=torch.cat([(freq/3.).pow(8)+.01,freq.new_zeros(3)])
    s=rms(obs.flatten(1)).clamp_min(1.e-7)
    prior=lambda x:torch.cat((x[:,:-3].clamp(-3.,3.),limit(x[:,-3:])),1)
    for steps,iters,sub,ridge,sharp in [((1,2),3,3,1.e-6,False),((1,2,3,4),3,5,1.e-8,True),((1,2,4,6,8),3,7,1.e-9,True)]:
        fit=torch.cat((first,obs[:,[i-1 for i in steps]].flatten(1)),1)
        def stack(v):
            x0,t=forward(v,n,period,k,steps,sub,sharp)
            return torch.cat((x0,t[:,:,:388].flatten(1)),1)
        for _ in range(iters):
            v,J=e.linearize(stack,x)
            R=J.mT@J
            G=R+torch.diag_embed((R.diagonal(dim1=-2,dim2=-1)+1.)*1.e-9+ridge*penalty)
            r=(fit-v)
            dz=torch.linalg.solve(G,J.mT@r[...,None]-ridge*(x*penalty)[...,None])[...,0]
            trial=prior(x+dz)
            ok=rms(fit-stack(trial))<rms(r)
            trial2=prior(x+.25*dz)
            x=torch.where(ok[:,None],trial,torch.where((rms(fit-stack(trial2))<rms(r))[:,None],trial2,x))
    def last(v):return forward(v,n,period,k,STEPS,8,True)[1]
    v,J=e.linearize(last,x)
    def pack(a):
        early=a[:,:10,:388].flatten(1,2)
        frame=a[:,8:,388:463]
        obs0=torch.stack((frame[:,:-2],frame[:,1:-1],frame[:,2:]),3)
        packet=obs0[:,:,torch.arange(75,device=dev),delay]
        out=a[:,10:,463:]-a[:,9:-1,463:]
        return early,packet,out
    hist,at,out=pack(v)
    H,A,B=pack(J)
    residual=obs.flatten(1)-hist
    rms0=rms(residual)
    late=rms(residual[:,-776:])
    floor=(late/.1).square().clamp(1.e-12,.01)
    reg=H.mT@H+torch.diag_embed(penalty*floor[:,None]+1.e-9)
    L=torch.linalg.cholesky(reg)
    C=torch.cholesky_solve(A.mT,L[:,None])
    D0=A@C
    cross=B@C
    ii,jj=e.keys(14,dev)[-2:]
    gap=rms(q[:,:,jj]-q[:,:,ii]).clamp_min(1.e-9)
    change=rms(q[:,:,ii[:9]]-q[:,:,:9]).clamp_min(1.e-9)
    diff=q[:,:,None]-at[:,None]
    def costs(d):
        level=rms(d)/s[:,None,None]
        pair=rms(d[...,jj]-d[...,ii])/gap[...,None]
        probe=rms(d[...,ii[:9]]-d[...,:9])/change[...,None]
        return level,pair,probe
    level,pair,probe=costs(diff)
    obj=level+pair+.17*probe
    row=torch.arange(b,device=dev)[:,None]
    col=torch.arange(m,device=dev)[None]
    best=obj.argmin(-1)
    pick=lambda a:a[row,best]
    gate=lambda a:a[row,col,best]
    cov=pick(D0)
    gain=pick(cross)
    I=torch.eye(75,device=dev,dtype=torch.double)
    base=pick(out)
    innov=gate(diff)
    def add(w):
        return base+(gain@torch.linalg.solve(cov+I/w,innov[...,None]))[...,0]
    low=add(1.)
    med=add(60.)
    hi=add(3000.)
    vanish=gate(obj)
    eig=torch.linalg.inv(cov+I/60.)
    press=((eig@innov[...,None])[...,0]/eig.diagonal(dim1=-2,dim2=-1))
    residual=rms(press)/gap
    radius=pick(B)@torch.cholesky_solve(pick(B).mT,L[:,None])-gain@eig@gain.mT
    risk=radius.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(0.).sqrt()*late[:,None]/gap
    trust=(1.+(vanish/.25).square()+(risk/.1).square()).reciprocal()
    power=rms(ctr(med))
    cap=lambda z:ctr(z)*(.6*gap/rms(ctr(z))).clamp_max(1.)[...,None]+z.mean(-1,True)
    safe=cap(med)
    view=torch.stack([med,low,base,hi,.5*(med+low),cap(base),safe,safe*trust[...,None],
               out[:,0,None].expand_as(base),ctr(med),cap(hi),low*trust[...,None]],2)
    rep=lambda a:a[:,None].expand(-1,m)
    lat=obj.sort(-1).values
    info=torch.stack([best+11.,rep(late/s),vanish,gate(pair),residual,gate(probe),gate(level),risk,rms(med-low)/gap,
         *[rep(a)for a in x[:,-3:].unbind(-1)],rep(slope),rep(rms0/s),power/gap,lat[...,1]-lat[...,0],
         trust,gap,rep(rms(init)),rep(L.diagonal(dim1=-2,dim2=-1).abs().amin(-1)),rep(late*0.+period),s[:,None].expand(-1,m),
         rep(slope*0.+k),rep((init.abs()>.01).double().sum(-1))],-1)
    return view,info


@torch.no_grad()
def solve(h,q,n):
    q=q.double()
    z=h.new_zeros(len(h),q.size(1),len(VIEW),16,dtype=D)
    t=z.new_zeros(len(h),q.size(1),len(INFO))
    candidates=[basis(h,n,c)for c in (0.,.125)]
    merit=torch.stack([v[3]for v in candidates],1)
    choice=merit.argmin(1)
    for i,period in enumerate((0.,.125)):
        init,pars,slope,cost,first,obs=candidates[i]
        ok=(choice==i)&(cost<.32)&(slope<.48)&(pars[:,1:].abs().amax(1)>.02)
        for ids in ok.nonzero().flatten().split(3):
            if not len(ids):continue
            v,u=solve_group(h[ids],q[ids],n,3,period,first[ids],init[ids],slope[ids],pars[ids],obs[ids])
            z[ids]=v
            t[ids]=u
    absent=t[...,0]<1.
    t[...,1:9]=torch.where(absent[...,None],torch.full_like(t[...,1:9],1000.),t[...,1:9])
    assert z.isfinite().all()and t.isfinite().all()
    return z,t
