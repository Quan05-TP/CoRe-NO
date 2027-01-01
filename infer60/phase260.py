"""H260. Factorized scalar wave inversion with unknown propagation speed.

Separate the unknown phase from each spatial Fourier frequency and the
unknown clock of the second aperture from the common speed.
"""
from functools import lru_cache
import numpy as np,torch
from . import cross243 as w,prepare188 as layout
from .design80 import rms,ctr
D=torch.double
NAMES=("Flight","Matched","Unupdated","Weak","Bare","PhaseOnly","Open","Average","Damped","Admit","Tight",
       "Joint","Low","Middle","Large","FreeLow","FreeHigh","Constant","Free","High")
INFO=("rate","age","history","level","change","early","pilot","nll","energy","sensitivity","noise","strength",
       "prior","gain","spread","support","stiff","horizon","width","velocity")
CONFIG=((4,.045,False),(6,.022,False),(8,.020,False),(5,.040,True),(8,.012,True))
EPS=1.e-12
SPEED=(.06,.10,.16,.22,.31,.42,.56,.72,.89,1.,1.18,1.43,1.69,2.,2.34,2.68,3.,3.5,4.,4.5,5.,6.,7.,8.)


@lru_cache(None)
def setup(device,n,k,pen,free):
    _,z,idx,_,_=layout.layout(n)
    xy=z[z[:,2]==1,:2]
    ids=np.stack([idx[z[:,2]==t]for t in range(1,11)])
    oi,oj=w.details(device,n)[1:3]
    late=layout.short.l.array(14)[0]
    target=np.array(layout.short.l.CORE)
    freq=np.array([(x,y)for x in range(0,k+1)for y in range(-k,k+1)
                     if (x>0 or y>0) and x*x+y*y<=k*k])
    wave=freq*2.*np.pi/n
    power=(freq**2).sum(-1)
    def basis(rows):
        phase=rows@wave.T
        return torch.as_tensor(np.hstack([np.cos(phase),np.sin(phase)]),device=device,dtype=D)
    A,B,C=map(basis,(xy,late[:,:2],target))
    X=A-A.mean(0,True)
    freq=torch.as_tensor(np.sqrt(np.tile(power,2))*(2.*np.pi/n),device=device,dtype=D)
    costs=(pen*(freq*n/(2.*np.pi))**2).exp()
    t=torch.arange(1,11,dtype=D,device=device)
    future=torch.arange(11,19,dtype=D,device=device)
    clock=torch.as_tensor(late[:,2],device=device,dtype=D)
    speeds=torch.as_tensor(SPEED,device=device,dtype=D)
    left=torch.linalg.solve(X.T@X+.002*torch.diag(costs),X.T)
    return torch.as_tensor(ids,device=device),oi,oj,X,B,C,freq,costs,t,future,clock,speeds,left


def design(speed,freq,t,free):
    phase=speed[:,None,None]*freq[None,None]*t[:,None]
    return torch.cat((phase.cos(),phase.sin()),-1)if free else phase.cos()


def identify(v,geo,free):
    ids,oi,oj,X,B,C,freq,costs,t,future,clock,speeds,left=geo
    coeff=v@left.T
    prev,mid,end=coeff[:,:-2],coeff[:,1:-1],coeff[:,2:]
    avg=(mid.square().sum(1)).clamp_min(EPS)
    num=(mid*(prev+end-2.*mid)).sum(1)
    trial=2.*((speeds[:,None]*freq[None]).cos()-1.)
    fit=((num[:,None]-trial[None]*avg[:,None]).square()/(avg+.07*avg.mean(1,True))[:,None]).sum(-1)
    initial=speeds[fit.argmin(1)]
    X0=torch.cat((X,X),1)if free else X
    gram=X0.T@X0
    rhs=v@X0
    weight=(costs.repeat(2)if free else costs).square()*(.003 if free else .0003)
    def solve(rate):
        T=design(rate,freq,t,free)
        G=gram*(T.mT@T)+torch.diag(weight)
        L=torch.linalg.cholesky(G)
        a=torch.cholesky_solve((rhs*T).sum(1)[:,:,None],L)[:,:,0]
        resid=v-(a[:,None]*T)@X0.T
        obj=resid.square().sum((1,2))+(weight*a.square()).sum(1)
        return obj,a,L,resid,T
    best=initial*0.+1.e12
    keep=initial
    for jump in (0.,-.14,.14,-.4,.4):
        rate=initial*(1.+jump)
        value=solve(rate)[0]
        keep=torch.where(value<best,rate,keep)
        best=torch.minimum(value,best)
    rate=keep
    for i in range(6):
        value,a,L,resid,T=solve(rate)
        keep=torch.where(value<best,rate,keep)
        best=torch.minimum(value,best)
        if i==5:break
        phase=rate[:,None,None]*freq[None,None]*t[:,None]
        deriv=-phase.sin()*t[:,None]*freq
        if free:deriv=torch.cat([deriv,phase.cos()*t[:,None]*freq],2)
        direct=(a[:,None]*deriv)@X0.T
        ct=(T*(direct@X0)).sum(1)
        back=torch.cholesky_solve(ct.unsqueeze(-1),L).squeeze(-1)
        ampl=(direct.square().sum((1,2))-(ct*back).sum(1)).clamp_min(.001)
        move=(direct*resid).sum((1,2))/ampl
        rate=(rate+move.clamp(-.34,.34)).clamp(.0005,12.)
    _,a,L,resid,_=solve(keep)
    return keep,a,L,resid


def case(h,q,n,k,reg,free):
    geo=setup(h.device,n,k,reg,free)
    ids,oi,oj,X,B,C,freq,costs,t,future,clock,speeds,left=geo
    v=h[:,ids].double()
    unit=rms(ctr(v).flatten(1)).clamp_min(1.e-9)
    delta=q[...,oj].double()-q[...,oi].double()
    prev=q[...,oi[:9]].double()-q[...,:9].double()
    late=q[...,oi].double()
    now=w.fault(delta)
    v=ctr(v)/unit[:,None,None]
    rate,a,L,resid=identify(v,geo,free)
    power=rms(ctr(v.diff(dim=1)).flatten(1)).clamp_min(.00003)
    dev=rms(resid.flatten(1))
    prior=rms(resid.diff(dim=1).flatten(1))/power
    def observe(A,t):
        R=torch.cat([A,A],1)if free else A
        return design(rate,freq,t.flatten(),free).unflatten(1,t.shape)*R
    O=observe(B,future[:,None]+clock[None])
    B0=C-C.mean(0,True)
    R=observe(B0,future[:,None].expand(-1,16))-observe(B0,(future-1.)[:,None].expand(-1,16))
    H=(O@a[:,None,:,None])[...,0]*unit[:,None,None]
    lower=ctr(late[:,:,None]-H[:,None,:,oi])
    res=ctr(delta[:,:,None]-(H[:,None,:,oj]-H[:,None,:,oi]))
    back=ctr(prev[:,:,None]-(H[:,None,:,oi[:9]]-H[:,None,:,:9]))
    fit=rms(lower)/w.fault(late)[:,:,None]
    slope=rms(res)/now[:,:,None]
    pilot=rms(back)/w.fault(prev)[:,:,None]
    score=fit+.65*slope+.2*pilot
    sel=score.argmin(-1)
    bi=torch.arange(len(h),device=h.device)[:,None]
    mi=torch.arange(q.size(1),device=h.device)[None]
    reduce=lambda x:x[bi,mi,sel]
    J=O[bi,sel]
    G=R[bi,sel]
    raw=(G@a[:,None,:,None])[...,0]*unit[:,None,None]
    Jo,Jd,Jp=J[:,:,oi],J[:,:,oj]-J[:,:,oi],J[:,:,oi[:9]]-J[:,:,:9]
    packet=torch.cat((reduce(lower),reduce(res),reduce(back)),2)
    Z=torch.cat([v-v.mean(2,True)for v in (Jo,Jd,Jp)],2)
    sensitivity=G@torch.cholesky_solve(Z.mT,L[:,None])
    inner=Z@torch.cholesky_solve(Z.mT,L[:,None])
    eye=torch.eye(75,device=h.device,dtype=D)
    def update(mult):
        return raw+(sensitivity@torch.linalg.solve(inner+eye*mult,packet[:,:,:,None]))[...,0]
    weak,exact=update(1.),update(.0003)
    cap=lambda a:a*(1.2*now/rms(a).clamp_min(EPS)).clamp_max(1.)[...,None]
    penalty=reduce(score)+dev[:,None]+prior[:,None]
    admit=(1.+(penalty/.35).pow(3.)).reciprocal()
    corrected=cap(exact)
    spread=score.sort(-1).values
    expand=lambda x:x[:,None].expand_as(now)
    metric=torch.stack([expand(rate),11.+sel,expand(dev),reduce(fit),reduce(slope),expand(power),
         reduce(pilot),penalty,rms(raw)/now,torch.linalg.vector_norm(sensitivity,dim=(2,3)),
         expand(prior),admit,expand(dev*0.+(.003 if free else .0003)),rms(corrected)/now,spread[:,:,1]-spread[:,:,0],
         expand(1./(1.+dev)),expand(reg+0.*dev),expand(t[-1]+0.*dev),expand(dev*0.+k),expand(dev*0.+float(free))],-1)
    return torch.stack((corrected,cap(raw),cap(weak),exact,raw,cap(.5*raw+.5*weak)),2),metric


def block(h,q):
    vals,info=zip(*(case(h,q,64,*spec)for spec in CONFIG))
    A=torch.stack(vals,2)
    B=torch.stack(info,2)
    p=B[:,:,:,7]
    logits=-(p+.001).log()*4.
    prob=logits.softmax(2)
    y=(A*prob[...,None,None]).sum(2)
    evidence=(B*prob[...,None]).sum(2)
    gain=evidence[...,11:12]
    raw,mid,weak,exact,opening,mean=y.unbind(2)
    est=raw*gain
    cond=lambda i,j:(A[:,:,i:j,0]*logits[:,:,i:j].softmax(-1)[...,None]).sum(2)
    methods=[est,raw,mid,weak,exact,mean,opening,A[:,:,:,0].mean(2),.65*raw,mid*gain,
        raw*gain.square(),(.55*raw+.45*mid)*gain,*A[:,:,:,0].unbind(2),cond(0,3),cond(3,5),.5*(A[:,:,2,0]+A[:,:,4,0])]
    assert len(methods)==len(NAMES)
    return torch.stack(methods,2),evidence


def solve(h,q):
    # Constant batch geometry for the iterative inverse.
    def fixed(x,y):
        num=len(x)
        ids=torch.arange(16,device=x.device).clamp_max(num-1)
        return tuple(v[:num]for v in block(x[ids],y[ids]))
    return tuple(torch.cat(v)for v in zip(*[fixed(x,y)for x,y in zip(h.split(16),q.split(16))]))
