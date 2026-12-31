"""Estimate propagators on repeated increments with no time-stationary component."""
from functools import lru_cache
import numpy as np,torch
from . import layout74 as l,network80 as n,generator81 as gen,movie94 as m
from .design80 import ctr,rms,dot

EPS=1.e-27
DELAYS=tuple(range(25,109))
SOLVERS=("Move","AdvectDiffuse","Damp","Biharmonic","Cubic","Spherical")
Q=("Fit","Free","NoUpdate","ReverseUpdate","Posterior","NoLag","Negative","FreeClock")
REPORT=("training","out","packet","now","confidence","displacement","condition","residual",
        "duration","speed0","speed1","decay","unit","base","evidence","weight")


def select(x,j):
    idx=j[...,None,None].expand(*j.shape,1,x.size(-1))
    return x.gather(-2,idx).squeeze(-2)


def atom(x):return torch.cat((x.real,-x.imag),-1)


def haar(y):
    # RMS unit used on historical increments only.
    return y/rms(y).clamp_min(EPS)[...,None]


def advance(x,g):
    i,j,k,r,s=n.keys(g,x.device)
    a=x[:,i].double()
    b=x[:,j].double()
    c=x[:,k].double()
    z=torch.cat((b-a,a[:,:,:9]-c),2).unflatten(1,(4,5))
    return z.transpose(1,2).flatten(2)


def packet(q,g):
    _,_,_,i,j=n.keys(g,q.device)
    a=q[:,:,i].double()
    return torch.cat((q[:,:,j].double()-a,a[:,:,:9]-q[:,:,:9].double()),2)


@lru_cache(None)
def build(g,period,radius,device):
    i,j,k,r,s=n.keys(g,"cpu")
    past=l.past(g)[0]
    x=np.concatenate([past[j.numpy()],past[i.numpy()[:,:9]]],axis=1).reshape(4,5,106,3)
    x=x.transpose(1,0,2,3).reshape(5,424,3)
    v=l.array(g)[0]
    q=np.r_[v[s.numpy()],v[r.numpy()[:9]]]
    target=np.c_[l.CORE,np.zeros(16)]
    assert np.array_equal(x[:,:,:2],np.broadcast_to(x[:1,:,:2],(5,424,2)))
    assert np.array_equal(x[:,:,2]-x[:1,:,2],5*np.arange(5)[:,None]+np.zeros((1,424)))
    fi=np.mgrid[-radius:radius+1,-radius:radius+1].reshape(2,-1).T
    fi=fi[(fi[:,0]>0)|((fi[:,0]==0)&(fi[:,1]>0))]
    fi=fi[np.argsort((fi**2).sum(1),kind="stable")]
    fi=fi[(fi**2).sum(1)<=radius**2]
    k=2.*np.pi*fi/period
    rho=np.linalg.norm(k,axis=1)
    to=lambda t:torch.as_tensor(np.ascontiguousarray(t),dtype=torch.double,device=device)
    H=to((x.reshape(-1,3)[:,:2]+.5)@k.T)
    Q=to((np.r_[q,target][:,:2]+.5)@k.T)
    return (m.phase(H),to(x[:,:,2].flatten()-2.),m.phase(Q),to(np.r_[q,target][:,2]),
            to(k),to(rho),to(gen.matrix()))


def initial(d,rho,k,P):
    # Estimate coherent motion from changes at 16 adjacent sites per corner.
    w=d[:,:4].unflatten(-1,(4,106))[...,81:97]
    mid=.5*(w[:,1:]+w[:,:-1])
    dt=(w[:,1:]-w[:,:-1])/5.
    grad=torch.einsum("btki,dij->btkjd",mid,P).flatten(1,3)
    vel=gen.solve(-grad[:,:,:2],dt.flatten(1),torch.ones_like(dt.flatten(1)))[0]
    vel=m.speed_bound(vel,6.)
    size=(grad[:,:,:2].square().sum(-1).mean(1).sqrt()/rms(ctr(mid).flatten(1))).clamp(.042,1.45)
    # A low-pass and power-law tail, with nonzero mass even out of band.
    ell=(size*.92).clamp(.09,.75)
    pole=rho[None]/ell[:,None]
    var=(1.+pole.square()).pow(-1.65)
    scale=(var/var.sum(-1,True)).sqrt()
    zero=torch.zeros_like(vel)
    decay=(rms(w[:,0].flatten(1)).log()-rms(w[:,3].flatten(1)).log())/15.
    decay=(decay/size.square()).clamp(.002,1.5)
    rate=torch.stack((vel,vel,zero,zero,m.speed_bound(vel/size[:,None].square(),20.),torch.stack((
                 (rms(dt.flatten(1))/rms(mid.flatten(1))/size).clamp(.05,4.),decay*0.),-1)),1)
    decay=torch.stack((decay*0.,decay,decay,decay*2.,decay*0.,decay*0.),1)
    start=torch.cat((rate,decay[:,:,None]),-1)
    s0=rho*0.
    X=k*0.
    a=torch.stack((k,k,X,X,k*rho[:,None].square(),torch.stack((rho,s0),-1)))
    b=torch.stack((s0,rho.square(),rho.square(),rho**4,s0,s0))
    return scale,start,torch.cat((a,b.unsqueeze(-1)),-1)


def profiles(F,theta):
    return torch.complex(-F[None,:,:,2]*theta[:,:,2,None],
                -(F[None,:,:,:2]*theta[:,:,None,:2]).sum(-1))


def train(d,geom,count=4,reg=2.e-4,steps=7,init=None):
    H,t,_,_,k,rho,P=geom
    y=d[:,:count].flatten(1)
    scale=rms(y).clamp_min(EPS)
    m0=y.mean(-1,True)
    y=((y-m0)/scale[:,None])
    length=y.size(1)
    weight,theta,F=initial(d,rho,k,P)
    if init is not None:theta=init
    # Estimate a single spatially uniform increment as an intercept.
    U=H[None,:length]*weight[:,None]
    time=t[:length]
    valid=H[None,4*424:]*weight[:,None]
    best=torch.full_like(theta[:,:,0],float("inf"))
    rate=theta.clone()
    eye=torch.eye(3,dtype=torch.double,device=d.device)
    I=torch.eye(2*len(k),dtype=torch.double,device=d.device)
    mu=torch.ones_like(best)*.004
    def fit(theta):
        z=profiles(F,theta)
        E=U[:,None]*torch.exp(time[:,None]*z[:,:,None])
        A=atom(E)
        X=A-A.mean(-2,True)
        A0=X.transpose(-1,-2)
        L=torch.linalg.cholesky(A0@X+reg*I)
        b=torch.cholesky_solve(A0@y[:,None,:,None],L).squeeze(-1)
        e=y[:,None]-m.project(b,X)
        return E,X,L,b,e
    for i in range(steps+1):
        E,X,L,b,e=fit(theta)
        error=(e.square().sum(-1)+reg*b.square().sum(-1))
        update=(error<best)
        rate=torch.where(update[...,None],theta,rate)
        best=best.minimum(error)
        if i==steps:break
        amp=torch.complex(*b.chunk(2,-1))
        factors=torch.cat((-1j*F[None,:,:,:2],-F[None,:,:,2:].to(amp.dtype)),-1)
        J=(E@(amp[...,None]*factors)).real*time[:,None]
        J=J-J.mean(-2,True)
        U0=J-X@torch.cholesky_solve(X.transpose(-2,-1)@J,L)
        G=U0.transpose(-1,-2)@J
        R=J.transpose(-1,-2)@e[...,None]
        step=torch.linalg.solve(.5*(G+G.transpose(-1,-2))+eye*(
              G.diagonal(dim1=-1,dim2=-2).abs()*mu[:,:,None]+.0001)[...,None,:],R)[...,0]
        if i:step=torch.where(update[...,None],step,last*.35)
        last=step
        mu=torch.where(update,.55*mu,mu*4.).clamp(.00001,.6)
        request=rate+step
        theta=torch.cat((request[:,:,:2].clamp(-34.,34.),request[:,:,2:].clamp(0.,12.)),-1)
    E,X,L,b,e=fit(rate)
    z=profiles(F,rate)
    future=valid[:,None]*torch.exp(t[4*424:,None]*z[:,:,None])
    forecast=m.project(b,atom(future)-atom(E).mean(-2,True))*scale[:,None,None]+m0[:,None]
    out=rms(forecast-d[:,None,4])/rms(d[:,4])[:,None]
    return dict(rate=rate,z=z,out=out,amp=b,reg=reg,L=L,offset=atom(E).mean(-2,True),weight=weight,
                unit=scale,mean=m0,fit=rms(e),E=E)



def forecast(d,q,geom,fit,held):
    # Each law gets its own clock. No true query timestamp is available.
    H,t,U,age,k,rho,P=geom
    scale=fit["unit"]
    y=(q-fit["mean"][:,None])/scale[:,None,None]
    signal=rms(ctr(q[...,:33])).clamp_min(EPS)
    x=rms(y).clamp_min(.00001)
    z=fit["z"]
    amp=torch.complex(*fit["amp"].chunk(2,-1))
    delay=torch.arange(25,109,device=q.device,dtype=torch.double)
    phase=torch.exp(z[:,:,None]*delay[:,None])
    W=U[None,None]*fit["weight"][:,None,None]*torch.exp(z[:,:,None]*age[:,None])
    raw=((amp[:,:,None]*phase)@W.transpose(-2,-1)).real
    shift=(fit["amp"]*fit["offset"][:,:,0]).sum(-1)
    obs=raw[:,:,:,:42]-shift[:,:,None,None]
    estimate=ctr(raw[:,:,:,42:])
    def scan(count):
        residual=rms(obs[:,None,:,:,:count]-y[:,:,None,None,:count])/x[:,:,None,None]
        # Clock likelihood is evaluated directly on the paid differences.
        score=-12.*(residual+.001).log()
        return residual.min(-1)[0],score.softmax(-1)
    err,prob=scan(42)
    before,short=scan(33)
    def at(weights):
        return torch.einsum("ntjc,njcd->ntjd",weights,estimate)
    pure=at(prob)
    peak=prob.amax(-1)
    clock=prob.argmax(-1)
    B=phase[:,None].expand(-1,y.size(1),-1,-1,-1).gather(
             3,clock[:,:,:,None,None].expand(-1,-1,-1,1,len(k))).squeeze(3)
    def design(B):
        mat=atom(W[:,None]*B[...,None,:])
        obs=mat[:,:,:,:42]-fit["offset"][:,None]
        dest=mat[:,:,:,42:]
        return torch.cat((obs,dest-dest.mean(-2,True)),3)
    A=design(B)
    obs0=m.project(fit["amp"][:,None],A[:,:,:,:42])
    base=m.project(fit["amp"][:,None],A[:,:,:,42:])
    I=torch.eye(42,device=d.device,dtype=torch.double)
    def condition(mat,obs):
        cov=mat@mat.transpose(-2,-1)
        K=cov[...,:42,:42]+I
        P=cov[...,42:,:42]
        root=torch.linalg.cholesky(.5*(K+K.transpose(-2,-1)))
        solved=(P@torch.cholesky_solve(obs[...,None],root)).squeeze(-1)
        var=cov[...,42:,42:].diagonal(dim1=-1,dim2=-2).mean(-1)
        rem=(var-(P*torch.cholesky_solve(P.transpose(-2,-1),root).transpose(-1,-2)).sum((-1,-2))/16.).clamp_min(0.)
        return solved,var,rem
    u=torch.linalg.solve_triangular(fit["L"][:,None],A.transpose(-2,-1),upper=False).transpose(-1,-2)
    delta,var,rem=condition(u,y[:,:,None]-obs0)
    post=base+delta
    fresh,_,_=condition(A/np.sqrt(fit["reg"]),y[:,:,None].expand_as(obs0))
    new=obs0-y[:,:,None]
    after=rms(new)/x[:,:,None]
    ratio=rms(pure)*scale[:,None,None]/signal[:,:,None]
    val=held["out"][:,None]
    loss=fit["fit"][:,None]
    penalty=(.22*(loss+.0003).log()+.26*(val+.0004).log()+.52*(err+.0006).log()
                  +.3*(ratio-2.5).clamp(0.,3.)-.07*peak.log())
    probs=(-7.*penalty).softmax(-1)
    posterior=(rem.sqrt()*loss*scale[:,None,None]/signal[:,:,None]).clamp_max(1.e6)
    rate=fit["rate"][:,None]
    details=[loss,val,err,after,peak,ratio,rem/var.clamp_min(1.e-28),posterior,delay[clock],
             *rate.unbind(-1),scale[:,None,None],signal[:,:,None],penalty,probs]
    diag=torch.stack(torch.broadcast_tensors(*details),-1)
    item=[post,fresh,base,base-delta,pure,at(short),-post,estimate.mean(-2)[:,None].expand_as(pure)]
    mixed=ctr(torch.stack(item,-2))*scale[:,None,None,None,None]
    clip=(4.*signal[:,:,None,None]/rms(mixed)).clamp_max(1.)
    return mixed*clip[...,None],diag


def result(h,q,g,period=128,radius=9,steps=7,reg=2.e-4):
    geom=build(g,period,radius,h.device)
    d=advance(h,g)
    packet0=packet(q,g)
    held=train(d,geom,4,reg,steps)
    full=train(d,geom,5,reg,2,held["rate"])
    pred,stats=forecast(d,packet0,geom,full,held)
    assert torch.isfinite(pred).all()and torch.isfinite(stats).all()
    assert pred.shape==(*q.shape[:2],len(SOLVERS),len(Q),16)
    return pred,stats


def run(h,q,g,period=128,radius=9,block=3,steps=7,reg=2.e-4):
    return tuple(map(torch.cat,zip(*(result(a,b,g,period,radius,steps,reg)for a,b in
                    zip(h.split(block),q.split(block))))))
