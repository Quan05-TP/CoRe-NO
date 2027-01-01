"""H200. Test a change in the transport velocity outside the history window.
Velocity changes are continuously estimated at each possible age.
"""
import torch
from . import engine197 as e
from .design80 import rms,ctr
D=e.D
F=e.F
VIEW=("Moving","Moved","Same","NoTest","HoldMotion","Forecast","MeanMoved","Velocity","MatchedStatic","Fresh","Mismatched","Invert",*e.VIEW)
INFO=(*e.INFO[:-F],"new_age","new_error","from_error","hold_move","hold_same","vx_shift","vy_shift","choose",
      "motion_prob","dispersion","change_rank","increment","alarm","norm","spread","coupling",*e.LAW)
STEPS=(1,2,4,6,8,9,10,11,12,13,14,15,16,17,18)


def forward(z,n,k,size,sub):
    # For translation-invariant evolution, adding a constant velocity after
    # time 10 translates the nominal solution by (age-10)*velocity.
    # Spatially anchored forces need not satisfy this relation.
    _,_,_,_,_,_,_,Z,X,Y,R,U,V,mask,dc,force=e.geom(z.device,n,k,size)
    x=z[:,:-2]
    u=(x[:,:-F]@Z).reshape(-1,size,size).clamp(-8.,8.)
    dx,dy,cross,vx,vy,fx,fy,rho,adv,s,c,ax,ay,bx,by,r1,r5=x[:,-F:,None,None].unbind(1)
    sym=-(dx*X**2+dy*Y**2+cross*X*Y)-1j*(vx*X+vy*Y)
    shift=-1j*(z[:,-2,None,None]*X+z[:,-1,None,None]*Y)
    dt=1./sub
    half=torch.exp(.5*dt*sym)
    src=(x[:,-F+9:-F+11]@force).reshape_as(u)
    term=-.5j*(fx*X+fy*Y)
    t4=-1j*(ax*X+ay*Y)
    t3=-1j*(bx*X+by*Y)
    ft=torch.fft.fft2
    inv=lambda v:torch.fft.ifft2(v).real
    grad=torch.stack((X,Y,Y/R,X/R),0)*1j
    def rhs(u,f):
        u=u.clamp(-9.,9.)
        a,b,c,j=inv(f[:,None]*grad).unbind(1)
        h=u.square()
        w=h/(1.+.2*h)
        flux=term*ft(h)+t4*ft(w*h)+t3*ft(w*u)
        g=adv*(a*c-b*j)+rho*(u-u*h)+src+r1*u+r5*u*h.square()/(1.+h)
        return (flux+ft(g))*mask
    f=ft(u)
    values=[]
    for j in range(1,19):
        if j==11:half=torch.exp(.5*dt*(sym+shift))
        for _ in range(sub):
            a=f*half
            q=rhs(inv(a),a)
            m=a+.5*dt*q
            b=(a+dt*rhs(inv(m),m))*half
            f=ft(inv(b).clamp(-8.,8.))
        if j>=9:values.append(f)
    return torch.stack(values,1)


def change(x,q,n,k,size,sub,held):
    b,m=q.shape[:2]
    dev=x.device
    oi,oj=e.keys(14,dev)[-2:]
    *_,X,Y,R,U,V,mask,dc,force=e.geom(dev,n,k,size)
    U0,V0=U[388:],V[388:]
    q=q.double()
    uq=q[:,:,oj]-q[:,:,oi]
    mz=q[:,:,:9]-q[:,:,oi[:9]]
    # Hold out a fixed 1/3 of the 33 paired locations and their pilot lags.
    keep=(torch.arange(33,device=dev)%3)!=1
    include=torch.empty((75,),device=dev,dtype=torch.bool)
    include[oi]=keep
    include[oj]=keep
    include[:9]=keep[:9]
    base=forward(torch.cat((x,x[:,:2]*0.),1),n,k,size,sub)
    ids=torch.arange(8,device=dev)
    t=ids.double()+1.
    active=torch.arange(75,device=dev)
    omega=torch.fft.fftfreq(size,device=dev,dtype=D)*(2.*e.PI*size/n)
    vx0=torch.zeros((b,m,8,2),device=dev,dtype=D)
    def sample(v):
        # Observe all 75 reading sites at their actual times after shifting
        # the Fourier fields. A separate shift is fitted to each query.
        time=(t[:,None]+dc-2.).clamp_min(0.)
        shift=v[...,None,:]*time[None,None,:,:,None]
        u=U0[:75]*torch.exp(-1j*shift[...,0,None]*omega)
        w=V0[:75]*torch.exp(-1j*shift[...,1,None]*omega)
        def ev(lo,hi):
            h=base[:,None,lo:hi]
            s=u@h
            sx=(u*(-1j*omega))@h
            return torch.stack([(s*w).sum(-1).real,(sx*w).sum(-1).real,
                    (s*w*(-1j*omega)).sum(-1).real],-1)/(size*size)
        z=torch.stack([ev(i,i+8) for i in range(3)],-2)
        z=z[:,:,:,active,dc]
        a=z[...,0]
        H=z[...,1:]*time[...,None]
        return a,H
    def losses(guess):
        a=guess-q[:,:,None]
        d=a[...,oj]-a[...,oi]
        u=a[...,oi[:9]]-a[...,:9]
        def take(k):
            level=rms(q[...,k]).clamp_min(1.e-7)[:,:,None]
            gap=rms(uq[...,k[oi]]).clamp_min(1.e-7)[:,:,None]
            lag=rms(mz[...,k[:9]]).clamp_min(1.e-7)[:,:,None]
            return .5*rms(a[...,k])/level+rms(d[...,k[oi]])/gap+.1*rms(u[...,k[:9]])/lag
        return torch.stack([take(include),take(~include),take(include|~include)],-1)
    def step(v,y,H,k):
        error=q[:,:,None]-y
        d=error[...,oj]-error[...,oi]
        G=H[...,oj,:]-H[...,oi,:]
        span=(rms(q[...,k])/rms(uq[...,k[oi]]).clamp_min(1.e-7)).clamp(1.,20.)[:,:,None,None]*.27
        j=torch.cat([H[...,k,:],G[...,k[oi],:]*span[...,None]],-2)
        r=torch.cat([error[...,k],d[...,k[oi]]*span],-1)
        A=j.transpose(-2,-1)@j
        reg=A.diagonal(dim1=-2,dim2=-1).mean(-1)*.00001+1.e-11
        sv=torch.linalg.eigvalsh(A)
        g=j.transpose(-2,-1)@r[...,None]
        dv=torch.linalg.solve(A+torch.diag_embed(reg[...,None].expand_as(v)),g)[...,0]
        return (v+dv.clamp(-3.,3.)).clamp(-6.,6.),sv
    v=vx0
    y,H=sample(v)
    cost=losses(y)
    for _ in range(5):
        v,sv=step(v,y,H,include)
        y,H=sample(v)
    fitted=losses(y)
    ix=torch.arange(b,device=dev)[:,None]
    iq=torch.arange(m,device=dev)[None]
    select=lambda vector,idx:vector[ix,iq,idx]
    a0=cost[...,0].argmin(-1)
    a1=fitted[...,0].argmin(-1)
    s0=select(cost,a0)
    s1=select(fitted,a1)
    initial=select(v,a1)
    conf=((s0[...,1]+1.e-7)/(s1[...,1]+1.e-7))
    # All 33 pairs may contribute after comparing the held-out errors.
    for _ in range(2):
        v,sv=step(v,y,H,include|~include)
        y,H=sample(v)
    final=losses(y)[...,2]
    win=final.argmin(-1)
    pick=select(v,win)
    age=win+11
    parent=cost[...,2].amin(-1)
    paid=final.amin(-1)
    val=select(sv,win)
    ratio=(val[...,0]/val[...,1].clamp_min(1.e-14)).clamp(0.,1.)
    def center(v,age):
        ix=torch.arange(b,device=dev)[:,None]
        def at(j):
            t=j.double()-10.
            dx=v*t.clamp_min(0.)[...,None]
            u=U0[75:]*torch.exp(-1j*dx[...,0,None,None]*omega)
            w=V0[75:]*torch.exp(-1j*dx[...,1,None,None]*omega)
            a=base[ix,j-9]
            return ((u@a)*w).sum(-1).real/(size*size)
        return at(age)-at(age-1)
    pred=center(pick,age)
    plain=center(vx0[:,:,0],cost[...,2].argmin(-1)+11)
    heldout=center(initial,a1+11)
    # Independent check for post-shift transfer under anchored forcing.
    z=torch.cat((x[:,None].expand(-1,m,-1),pick),-1).flatten(0,1)
    actual=forward(z,n,k,size,sub).unflatten(0,(b,m))
    def at(j):
        a=actual[ix,iq,j-9]
        return ((U0[75:]@a)*V0[75:]).sum(-1).real/(size*size)
    acted=at(age)-at(age-1)
    switch=(conf>2.5)&(parent>.15)&(paid<.42)&(ratio>.001)
    prob=(1.+(2./conf).pow(4)+(paid/.3).square()).reciprocal()
    alarm=torch.minimum(parent,paid)+held
    norm=rms(uq)
    gap=final.sort(-1).values
    return (pred,plain,heldout,acted,switch,prob,
            (age,paid,parent,s1[...,1],s0[...,1],pick[...,0],pick[...,1],switch,prob,
             rms(pred-acted),ratio,norm,alarm,rms(q),gap[...,1]-gap[...,0],conf))


@torch.no_grad()
def solve(h,q,n,k=5,reg=.25,grid=64,sub=6,alpha=1.e-6,batch=6):
    out=[]
    for a,b in zip(h.split(batch),q.split(batch)):
        x,first,obs,freq=e.initial(a,n,k,reg)
        x,check=e.fit(x,n,k,freq,first,obs,grid,sub,5.e-8,alpha)
        old,info=e.posterior(x,obs,b,n,k,freq,grid,sub,check)
        pred,plain,hold,acted,which,prob,aux=change(x,b,n,k,grid,sub,info[...,1])
        get=lambda name:old[:,:,e.VIEW.index(name)]
        stat=get("Weighted")
        same=get("High")
        risk=info[...,e.INFO.index("mismatch")]
        bounded=lambda z:ctr(z)*((.45*aux[11]/rms(ctr(z))).clamp_max(1.))[...,None]+z.mean(-1,True)
        mixed=bounded(stat)
        raw=torch.where(which[...,None],acted,mixed)
        shrink=(1.+(torch.where(which,aux[1],risk)/.70).pow(4.)).reciprocal()
        final=raw*shrink[...,None]
        blend=mixed+(pred-mixed)*prob[...,None]
        views=[final,pred,mixed,blend,hold,plain,(pred+acted)*.5,acted,same,raw,final.flip(-1),-final]
        extra=torch.stack(aux,-1)
        y=torch.cat((torch.stack(views,2),old),2)
        d=torch.cat((info[...,:-F],extra,info[...,-F:]),-1)
        assert y.isfinite().all() and d.isfinite().all() and len(INFO)==d.size(-1)
        out.append((y,d))
    return tuple(torch.cat(v)for v in zip(*out))
