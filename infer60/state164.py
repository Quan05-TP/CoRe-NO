"""H164. Fit the multiplier to absolute observations with velocity initialization
from one-step measurements. Use phase, attenuation, unknown clock and the
conditional discrepancy on held-out pilot differences. No panel arguments.
"""
from functools import lru_cache
import torch,numpy as np
from . import law157 as f
from .design80 import ctr,rms,dot

EPS=1.e-27
SOLVERS=("Shift","ShiftDiff","Fast","Slower","Damped","Axes","Radial","Noisy","AxesMotion","FastDiff")
BANDS=(3,4,5,6,7,9)
STATS=("residual","held","current","lag","level","spread","dt","vx","vy","decay","speed0","speed1",
       "band","clock","cost","drained","safety","rel","condition")
CLOCK=tuple(range(25,110))


@lru_cache(None)
def geometry(g,band,device,period=128):
    coord=f.l.past(g)[0].copy()
    order=np.argsort(coord[:,2],kind="stable")
    coord=coord[order]
    front=int(np.sum(coord[:,2]<=18))
    assert len(coord)==4060 and front==3248
    kg=np.mgrid[-band:band+1,-band:band+1].reshape(2,-1).T
    kg=kg[(kg[:,0]>0)|((kg[:,0]==0)&(kg[:,1]>0))]
    kg=kg[np.argsort((kg**2).sum(1),kind="stable")]
    k=kg*(2.*np.pi/period)
    xy=f.l.array(g)[0]
    target=np.c_[f.l.CORE,np.zeros(16)]
    to=lambda z:torch.as_tensor(np.ascontiguousarray(z),device=device,dtype=torch.double)
    age=to(coord[:,2])
    H=f.m.phase(to((coord[:,:2]+.5)@k.T))
    Q=f.m.phase(to((np.r_[xy,target][:,:2]+.5)@k.T))
    theta=to(k)
    rate=theta.square().sum(-1)
    ax=theta.pow(4).sum(-1)
    a=theta*0.
    z=rate*0.
    A=torch.stack((theta,theta,theta,theta,a,a,a,theta,theta,theta))
    B=torch.stack((z,rate,z,z,rate,ax,rate.square(),rate,ax,rate))
    F=torch.cat((A,B[...,None]),-1)
    return torch.as_tensor(order,device=device),H,age,Q,to(xy[:,2]),theta,F,front


def start(h,g):
    a,b,*_=f.n.keys(g,h.device)
    u=h[:,a[:,:]].double().unflatten(1,(4,5))[:,:,:4,81:97]
    v=h[:,b[:,:]].double().unflatten(1,(4,5))[:,:,:4,81:97]
    P=torch.as_tensor(f.gen.matrix(),device=h.device,dtype=torch.double)
    deriv=torch.einsum("bsni,dij->bsnjd",.5*(u+v),P).flatten(1,3)
    grad=deriv[...,:2]
    diff=(v-u).flatten(1)
    rank=rms(grad.flatten(1)).clamp_min(EPS)
    X=torch.cat((-grad,deriv[...,2:3]+deriv[...,4:]),-1)
    A=X/rank[:,None,None]
    B=diff/rank[:,None]
    I=torch.eye(3,dtype=torch.double,device=h.device)
    rate=torch.linalg.solve(A.transpose(1,2)@A+I*.001,A.transpose(1,2)@B[...,None]).squeeze(-1)
    vel=rate[:,:2].clamp(-16.,16.)
    decay=rate[:,2].clamp(0.,3.)
    vel0=vel*0.
    ratio=(rms(deriv[...,2]+deriv[...,4])/rank).square().clamp(.001,1.)
    hyper=(.7*decay/ratio).clamp(.015,4.)
    speed=torch.stack((vel,vel,vel*1.28,vel*.78,vel0,vel0,vel0,vel*.68,vel,1.24*vel),1)
    z=decay*0.
    damp=torch.stack((z,decay,z,z,decay,hyper,hyper,decay,hyper,decay),1)
    return torch.cat((speed,damp[...,None]),-1)


def fit(h,geom,init,full,steps,reg):
    order,H,t,Q,dt,k,F,front=geom
    length=len(t)if full else front
    y=h[:,order[:length]].double()
    center=y.mean(1,True)
    scale=rms(y-center).clamp_min(EPS)
    y=(y-center)/scale[:,None]
    theta=init
    best=torch.full_like(theta[...,0],torch.inf)
    mu=torch.ones_like(best)*.0005
    I=torch.eye(2*len(k),device=t.device,dtype=t.dtype)
    I3=I[:3,:3]
    factors=torch.cat((-1j*F[...,:2],-F[...,2:].to(H.dtype)),-1)
    time=t[:length,None]
    rate=theta.clone()
    def evaluate(z):
        B=H[:length]*torch.exp(z[:,:,None]*time)
        phi=f.atom(B)
        mean=phi.mean(2,True)
        A=phi-mean
        L=torch.linalg.cholesky(A.transpose(-2,-1)@A+reg*I)
        coeff=torch.cholesky_solve(A.transpose(-2,-1)@y[:,None,:,None],L)
        e=y[:,None]-(A@coeff).squeeze(-1)
        return B,A,L,coeff,e,mean
    for j in range(steps+1):
        E,X,L,c,e,off=evaluate(f.profiles(F,theta))
        cost=e.square().sum(-1)+reg*c.square().sum((-2,-1))
        accept=cost<best
        best=best.minimum(cost)
        rate=torch.where(accept[...,None],theta,rate)
        if j==steps:break
        amp=torch.complex(*c.chunk(2,-2))
        J=(E@(amp*factors)).real*time
        J=J-J.mean(-2,True)
        A=J-X@torch.cholesky_solve(X.transpose(-1,-2)@J,L)
        G=A.transpose(-1,-2)@J
        step=torch.linalg.solve(.5*(G+G.transpose(-1,-2))+I3*(
             G.diagonal(dim1=-1,dim2=-2).abs()*mu[...,None]+1.e-10)[...,None,:],
             J.transpose(-1,-2)@e[...,None]).squeeze(-1)
        if j:step=torch.where(accept[...,None],step,last*.38)
        last=step
        mu=torch.where(accept,.45*mu,mu*3.).clamp(1.e-8,1.)
        move=rate+step
        theta=torch.cat((move[...,:2].clamp(-18.,18.),move[...,2:].clamp(0.,20.)),-1)
    z=f.profiles(F,rate)
    B,X,L,c,e,off=evaluate(z)
    amp=torch.complex(*c.squeeze(-1).chunk(2,-1))
    offset=center-scale[:,None]*(off@c).squeeze(-1).squeeze(-1)
    x=h[:,order[front:]].double()
    forecast=(amp[:,:,None]*torch.exp(z[:,:,None]*t[front:,None])*H[front:]).sum(-1).real
    hold=rms(forecast*scale[:,None,None]+offset[...,None]-x[:,None])/scale[:,None]
    return dict(z=z,rate=rate,amp=amp*scale[:,None,None],offset=offset,error=rms(e),held=hold,
                regularization=reg,X=L,unit=scale,off=off)


def project(h,q,g,geom,held,full,start,band,clock_grid=CLOCK):
    order,H,t,Q,dt,k,F,front=geom
    z,amp=full["z"],full["amp"]
    steps=torch.as_tensor(clock_grid,device=q.device,dtype=t.dtype)
    phases=torch.exp(z[:,:,None]*steps[:,None])
    W=Q[:75]*torch.exp(z[:,:,None]*dt[:,None])
    obs=((amp[:,:,None]*phases)@W.transpose(-2,-1)).real+full["offset"][...,None,None]
    i,j=f.n.keys(g,q.device)[-2:]
    change=obs[...,j]-obs[...,i]
    packet=f.packet(q,g)
    u=q.double()
    delta=packet[...,:33]
    previous=packet[...,33:]
    rms0=rms(delta)
    signal=(rms0+.18*rms(previous)+1.e-8*full["unit"][:,None]).clamp_min(EPS)
    level=(rms(ctr(u))+.05*full["unit"][:,None]).clamp_min(EPS)
    r=rms(change[:,None]-delta[:,:,None,None])/signal[:,:,None,None]
    # Clock alignment excludes earlier pilots for a separate time check.
    levelidx=torch.cat([i,j])
    gap=rms(obs[:,None,...,levelidx]-u[:,:,None,None,levelidx])/level[:,:,None,None]
    dis=r+.35*gap
    hist=held["held"]
    clock=dis.argmin(-1)
    get=lambda t:t.gather(-1,clock[...,None])[...,0]
    lag=rms((obs[...,i[:9]]-obs[...,:9])[:,None]-previous[:,:,None,None])/signal[:,:,None,None]
    cur=get(r)
    lag=get(lag)
    dif=get(gap)
    u0=(amp[:,:,None]*phases*(torch.exp(-z[:,:,None])-1.))@Q[75:].T
    targets=ctr(-u0.real)
    loss=dis+.25*rms((obs[...,i[:9]]-obs[...,:9])[:,None]-previous[:,:,None,None])/signal[:,:,None,None]
    probs=(-6.*(loss+2.e-5).log()).softmax(-1)
    raw=torch.einsum("ntjc,njcd->ntjd",probs,targets)
    extrap=rms(raw)/signal[...,None]
    power=raw*(6./extrap.clamp_min(6.))[...,None]
    peak=probs.amax(-1)
    fit=full["error"][:,None]
    hist=hist[:,None]
    cost=.21*(fit+1.e-6).log()+.22*(hist+2.e-6).log()+.31*(cur+2.e-5).log()+.14*(lag+2.e-5).log()+.12*(dif+2.e-6).log()
    cost=cost+.22*(extrap-2.).clamp(0.,5.)
    shape=cost.shape
    base=torch.zeros_like(cost)
    par=full["rate"][:,None]
    stats=[fit,hist,cur,lag,dif,peak,steps[clock],*par.unbind(-1),*start[:,None,:,:2].unbind(-1),
           base+band,loss.amin(-1),cost,extrap,rms(delta)[:,:,None]/level[:,:,None],
           signal[:,:,None],full["unit"][:,None,None]]
    return power,torch.stack(torch.broadcast_tensors(*stats),-1)


def solve(h,q,g,band,reg,period=128):
    geo=geometry(g,band,h.device,period)
    init=start(h,g)
    held=fit(h,geo,init,False,12,reg)
    full=fit(h,geo,held["rate"],True,4,reg)
    return project(h,q,g,geo,held,full,init,band)


def build(h,q,g,bands=BANDS,reg=1.e-7,period=128):
    rows=[]
    for band in bands:
        block=6 if band<=5 else 4 if band<=7 else 2
        seq=[solve(a,b,g,band,reg,period)for a,b in zip(h.split(block),q.split(block))]
        rows.append(tuple(map(torch.cat,zip(*seq))))
    v,d=tuple(torch.cat(a,2)for a in zip(*rows))
    assert v.isfinite().all()and d.isfinite().all()
    return v,d


def recover(v,d,reference):
    rel=(d[...,14].amin(-1,True)-d[...,14])
    prob=(5.*rel).softmax(-1)
    P=(v*prob[...,None]).sum(2)
    stat=(prob[...,None]*d).sum(2)
    train,past,now,lag,level,peak=stat[...,:6].unbind(-1)
    disagreement=(rms(v-P[:,:,None])*prob).sum(2)/(rms(P)+.06*stat[...,17]).clamp_min(EPS)
    score=(train/.02+past/.035+now/.08+lag/.12+level/.05+disagreement/.35)
    w=1./(1.+score**3)
    def combine(weight,point):
        return ctr(reference+weight[...,None]*(point-reference))
    return combine(w,P),P,w,stat,prob,disagreement
