"""Observable features and cross-fitted response operators for H72.

A phase-spectrum and a signed residual kernel are fitted on a single
exterior side, evaluated on the opposite side, then re-fitted on the
whole support for new predictions. Every time-indexed query is isolated.
"""
from functools import lru_cache
import torch
import numpy as np
from reach53.frames import dct
from reach53.aperture import design
from . import transport72 as tr, exterior70 as ex, sim72 as sim
from .grid68 import source_book,SHIFTS
from .episodes69 import gather

CAND=("SelfScale","AKR","Propagate","Residual","Zero")
K=len(CAND)
H=32
BANDS=(1,2,3,10)
L=len(BANDS)
EPS=1.e-24


def sq(z):return z.square().mean(-1,True)


def rms(z):return sq(z).clamp_min(1.e-48).sqrt()


def unit(z):return z/z.square().sum(-1,True).clamp_min(1.e-48).sqrt()


def ctr(z):return z-z.mean(-1,True)


def dot(a,b):return a@b.transpose(-1,-2)


@lru_cache(None)
def groups(g,device):
    xy,ix,y=source_book("Cavity",g)
    index=[]
    for sgn in (-1,1):
        ids=np.where(sgn*np.tile(SHIFTS,4)>0)[0]
        assert len(ids)==16
        # Both sides exclude every address of each other's entire problem.
        for batch in (ix,y):
            assert np.all(sgn*(xy[batch[ids]][...,0]+.5)>0.)
        index.append(ids)
    return torch.as_tensor(np.stack(index),device=device)


@lru_cache(None)
def basis(device):
    return torch.as_tensor(dct(),dtype=torch.double,device=device)


def blocks(z):
    return (z@basis(z.device)).split(BANDS,-1)


def cross(mapset,v,g,a):
    ids=groups(g,v.device)
    n=v.size(0)
    w,skill,uncert=tr.operator(mapset.flatten(0,1),g,a,.026)
    w=w.unflatten(0,(n,3))
    d=tr.apply(v[:,ids].flatten(0,1),w[:,[2,1]].flatten(0,1),g,a)
    predicted=d.reshape(n,H,16)[:,ids.flatten().argsort()]
    current=tr.apply(v[:,H:],w[:,0],g,a)
    return torch.cat((predicted,current),1),torch.stack((
        skill.view(n,3),uncert.view(n,3).clamp_min(1.e-18).log()),2).flatten(1)


def residual(g,v,y,base,tau=.18):
    """Learn physical residuals on raw increments. No division by the
    amplitude of any individual historical response or tiny feature.
    """
    e=y.double()-base[:,:H]
    now=v.double()
    a,b,c=now[...,:27].reshape(*v.shape[:2],3,9).unbind(-2)
    x=ctr(c)
    inc=c-b
    acc=c-2.*b+a
    shape=base-base.mean(-1,True)
    n=len(v)
    ids=groups(g,v.device)
    def fit(xs,r,q):
        xf=[]
        qf=[]
        for s,t,w in zip(xs,q,(1.,.5,.45,.75)):
            scale=s.square().mean((-2,-1),True).clamp_min(1.e-48).sqrt()
            gain=w/(s.size(-1)**.5)
            xf.append(gain*s/scale)
            qf.append(gain*(t/scale).clamp(-10.,10.))
        p,z=torch.cat(xf,-1),torch.cat(qf,-1)
        gram=dot(p,p)
        eye=torch.eye(r.size(-2),device=v.device,dtype=r.dtype)
        coef=torch.linalg.solve_ex(gram+tau*eye,r,check_errors=False)[0]
        return dot(z,p)@coef
    inp=(ctr(inc),acc,x,shape)
    held=fit([u[:,ids.flip(0)]for u in inp],e[:,ids.flip(0)],[u[:,ids]for u in inp])
    q=fit([u[:,:H]for u in inp],e,[u[:,H:]for u in inp])
    direction=torch.cat((held.reshape(n,H,16)[:,ids.flatten().argsort()],q),1)
    # Trust region tied only to the observed query and frozen base.
    radius=1.5*rms(shape)+.10*rms(inc)+.04*rms(acc)
    delta=ctr(direction)
    return base+delta*(radius/rms(delta)).clamp_max(1.)


def pilot(v):
    a,b,c=v[...,:27].double().unflatten(-1,(3,9)).unbind(-2)
    p=c-b
    d=b-a
    diff=p-d
    now=ctr(c)
    def ang(x,y):return (unit(x)*unit(y)).sum(-1,True)
    def slope(x):
        pairs=x[...,:8].unflatten(-1,(4,2))
        return rms(pairs[...,0]-pairs[...,1])/rms(ctr(x))
    def peak(z):return unit(z).pow(4).sum(-1,True)
    speed=rms(p)
    scale=(sq(p)+sq(d)+.000004*sq(now)).clamp_min(1.e-48).sqrt()
    context=torch.cat((speed.log()-rms(now).log(),rms(diff).log()-speed.log(),
          speed.log()-rms(d).log(),ang(now,ctr(p)),ang(now,ctr(diff)),ang(ctr(p),ctr(d)),
          slope(c),slope(p),slope(diff),peak(now),peak(p),peak(diff),
          rms(ctr(p))/speed,(rms(p)-rms(d))/scale),-1)
    pattern=torch.cat((unit(ctr(p)),unit(ctr(d)),unit(now)), -1)/3.**.5
    return scale,context,pattern


def risk_blocks(hist,y):
    """Aggregate evidence in physical units before rescaling, per band."""
    def block(m,r):
        res=m-r
        loss=(sq(res)+1.e-48).sqrt().squeeze(-1)
        den=(sq(r)+1.e-48).sqrt().squeeze(-1)
        s=(sq(m)+1.e-48).sqrt().squeeze(-1)
        skill=(r*m).mean(-1)/(s*den).clamp_min(1.e-46)
        return torch.cat((loss,s,den),-1),skill
    amounts,angles=zip(*(block(m,r)for m,r in zip(blocks(hist),blocks(y[:,:,None]))))
    value=torch.stack(amounts,-2)
    return value,torch.stack(angles,-2)


def summaries(value,angle,weights,scale):
    # weights B,T,H, value B,H,L,2K+1
    t=weights.shape[1]
    amount=(weights@value.flatten(-2)).unflatten(-1,(L,2*K+1))
    cost=amount[...,:-1]/amount[...,-1:].clamp_min(EPS)
    direction=weights@angle.flatten(-2)
    ratio=amount[...,-1].log()-scale.log()
    return torch.cat((cost.flatten(-2),direction,ratio),-1)


def signed(z):return z.asinh().clamp(-10.,10.).float()


def context(g,signals,pil,bank,y,transport,a):
    # A pilot-only public evidence vector. Supports fitted field and policy heads.
    h=bank[:,:H]
    n,m=pil.shape[:2]
    unit0,c,pat=pilot(torch.cat((signals[:,:H,:27],pil),1))
    u=unit0[:,H:]
    now=c[:,H:]
    sim=dot(pat[:,H:],pat[:,:H]).abs()
    sim=sim-.15*(unit0[:,:H].log().transpose(1,2)-u.log()).abs().clamp_max(5.)
    w=(5.*sim).softmax(-1)
    flat=torch.full_like(w,1./H)
    readings,angle=risk_blocks(h,y.double())
    e=summaries(readings,angle,flat,u)
    local=summaries(readings,angle,w,u)
    ids=groups(g,y.device)
    # Each side gets a separate denominator, including silent cases.
    denom=readings[:,ids].mean(2)
    rel=denom[...,:K]/denom[...,-1:].clamp_min(EPS)
    bad=rel.amax(1).flatten(-2)
    gram=dot(ctr(h-y.double()[:,:,None]),ctr(h-y.double()[:,:,None]))/16.
    gram=gram.mean(1)/sq(ctr(y.double())).mean(1,True).clamp_min(1.e-48)
    static=torch.cat((bad,gram.flatten(-2),transport),-1)
    hist=torch.cat((e,local,static[:,None].expand(-1,m,-1),
                  w@c[:,:H]-now,c[:,:H].mean(1,True)-now,sim.amax(-1,True),
                  sim.mean(-1,True),w.square().sum(-1,True)), -1)
    layout=(torch.arange(12,device=pil.device)==a+6*int(g==14)).double()
    basic=torch.cat((now,layout.expand(n,m,-1)),-1)
    return u,signed(basic),signed(hist)


PILOT=14+12
MEMORY=2*L*(3*K+1)+L*K+K*K+6+28+3
POLICY=PILOT+MEMORY
CURRENT=14+L*K*K+2
INPUT=POLICY+CURRENT+K*16


def form(g,a,v,y,maps,model):
    w=ex.packets(model,v,g,a).double()
    akr=ex.krige(v,g,a).double()
    sp,u=cross(maps,v,g,a)
    rs=residual(g,v,y,w)
    z=torch.stack((w,akr,sp,rs,torch.zeros_like(w)),2)
    return z,u


def ordered(g,a,signals,pil,bank,y,meta):
    u,past,features=context(g,signals,pil,bank,y,meta,a)
    assert past.size(-1)==PILOT and features.size(-1)==MEMORY
    return u,torch.cat((past,features),-1)


def observed(v,bank,g,a):
    current=bank[:,H:]
    _,_,_,ctx=ex.features(v[:,H:],g,a)
    ii,jj=ex.indices(design(g)[a])
    delta=v[:,H:,ii.tolist()].double()-v[:,H:,jj.tolist()].double()
    scale=rms(delta)
    # Paid contextual amplitude. Never estimate by pooling current queries.
    u=(sq(delta)+.000004*sq(ctr(v[:,H:].double()))).clamp_min(1.e-48).sqrt()
    v0=current/u.unsqueeze(-2)
    grams=torch.cat([(dot(f,f)/f.shape[-1]).flatten(-2)for f in blocks(v0)],-1)
    current_stats=torch.cat((ctx.double(),grams,rms(ctr(delta)).log()-scale.log(),
                            rms(delta).log()-rms(ctr(v[:,H:,:27].double())).log()),-1)
    assert current_stats.size(-1)==CURRENT
    return u,signed(current_stats),v0


def encode(g,a,x,y,q,maps,model):
    v=torch.cat((x,q),1)
    bank,meta=form(g,a,v,y,maps,model)
    _,past=ordered(g,a,v,q[...,:27],bank,y,meta)
    u,ctx,bank=observed(v,bank,g,a)
    encoded=torch.cat((past,ctx,bank.flatten(-2).float()),-1)
    assert encoded.size(-1)==INPUT
    return encoded,u
