"""Transfer the gain of a candidate correction via matched exterior errors.

The first four proposals need only the current observation. The fifth uses
the candidate law, and the sixth uses an archive-conditioned prior. Keep the
history-free versions on the very same feature and optimization paths.
"""
from functools import lru_cache
import torch
import numpy as np
from . import physical73 as phy, subspace63 as sp, evidence72 as e
from . import book70 as b

CAND=("SelfScale","AKR","Zero","Kernel","Dynamic","Reweighted")
K=len(CAND)
H=32
DIAG=6
BASIC=14+12+14+2
PHASE=phy.F+3+6
CROSS=3*K*K
MEMORY=9*K+12
PAID=BASIC+CROSS+PHASE+MEMORY
INPUT=PAID+16*K
# Each action receives pilot-only, paid-schema and history risk features.
QBASE=14+12
QH=12+9*K+4
QK=PHASE+6
QINPUT=QBASE+QK+QH


@lru_cache(None)
def spatial(g,a,device):
    ids,xy=sp.index(b.design(g)[a])
    return torch.as_tensor(ids[:,:len(xy)],device=device),sp.View(xy,device)


def center(z):return z-z.mean(-1,True)


def size(z):return z.square().mean(-1).clamp_min(1.e-54).sqrt()


def prepare(g,x):
    u=phy.bank(g,-1,x.device)
    pil=x[:,:,0,:27]
    # Compute a separate prior for each held-out side. Its fit never
    # sees the held-out side of the same history.
    v=u.evidence(pil)[1].log_softmax(-1).clamp_min(-16.)
    v=v-v.amax(-1,True)
    ids=e.groups(g,x.device)
    h0=v.mean(1,True)
    other=v[:,ids.flip(0)].mean(2,True).expand(-1,-1,H//2,-1)
    hist=other.flatten(1,2)[:,ids.flatten().argsort()]
    return h0,hist


def phase(basis,w,m,scale):
    family=w@basis.family
    mean=(m*w[...,None]).sum(-2)
    within=(scale*basis.left*w).sum(-1)
    between=((m-mean[...,None,:]).square().mean(-1)*w).sum(-1)
    total=(scale*basis.total*w).sum(-1)
    signal=mean.square().mean(-1)
    unit=(within+between+signal+total).clamp_min(1.e-53)
    desc=w@basis.spec
    return torch.cat((family,desc,
        torch.stack((w.amax(-1),w.square().sum(-1),within/unit,between/unit,total/unit,signal/unit),-1)),-1)


def bank(g,a,v,context,anchor):
    u=phy.bank(g,a,v.device)
    shape=(*v.shape[:-1],16)
    first=b.ex.packets(anchor,v,g,a).double()
    ker=b.ex.krige(v,g,a).double()
    ids,view=spatial(g,a,v.device)
    z=v.flatten(0,1)
    h=z.double()[:,ids]
    info=view.infer(h[:,0],h[:,1],sp.lift(z))
    mu=sp.mixture(info,info["score"].softmax(1))[0].view(shape)
    _,s,p,r=u.evidence(v)
    weights=phy.arguments(s,u.lp,context)
    alone=phy.arguments(s,u.lp,0.)
    var=r*u.left
    plain=phy.median(p,var,alone)
    dynamic=phy.median(p,var,weights)
    # Hard upper bound on extrapolation relative to measured increments.
    i,j=e.ex.indices(b.design(g)[a])
    d=v[...,i.tolist()].double()-v[...,j.tolist()].double()
    scale=size(d)
    radius=4.*size(center(d))+.05*scale
    def safe(t):return center(t)*(radius/size(center(t))).clamp_max(1.)[...,None]
    dc=first.mean(-1,True)
    values=torch.stack((first,ker,torch.zeros_like(first),safe(mu)+dc,
                        safe(plain)+dc,safe(dynamic)+dc),-2)
    return values,phase(u,alone,p,r),scale


def expand(g,a,q):
    tag=torch.arange(12,device=q.device)==a+6*int(g==14)
    return tag.double().expand(*q.shape[:2],-1)


def risk(g,buf,label,hist,pil):
    # Signed transfer of risk improvements, at equal information per probe.
    u,v,r=e.pilot(torch.cat((hist,pil),1))
    target=label.double()
    root=size(center(target))
    loss=size(center(buf-target[:,:,None,:]))
    mass=root.mean(1,True).clamp_min(1.e-24)
    gap=(loss[:,:,:1]-loss)/mass[:,:,None]
    local=gap.clamp(-8.,8.)
    win=(loss<loss[:,:,:1]).double()
    ids=e.groups(g,pil.device)
    block=gap[:,ids].mean(2)
    centered=center(buf-buf[:,:,:1])
    direction=center(target-buf[:,:,0])[:,:,None]
    den=size(centered).clamp_min(1.e-24)
    signed=(direction*centered).mean(-1)/den/mass[:,:,None]
    sim=(r[:,H:]@r[:,:H].transpose(-1,-2)).abs()
    sim=sim-.12*(u[:,H:].log()-u[:,:H].log().transpose(-1,-2)).abs().clamp_max(6.)
    w=(sim*5.).softmax(-1)
    global_info=torch.cat((gap.mean(1),win.mean(1),gap.std(1,unbiased=False),block.amin(1),
                         block.amax(1),signed.mean(1),den.mean(1)/mass),-1)
    cov=torch.cat((w@local,w@signed,
                  global_info[:,None].expand(-1,pil.size(1),-1),
                  v[:,:H].mean(1,True)[...,:6]-v[:,H:,:6],
                  sim.mean(-1,True),sim.amax(-1,True),w.square().sum(-1,True),
                  mass.log()[:,None]-u[:,H:].log(),
                  u[:,:H].log().mean(1,True)-u[:,H:].log(),
                  u[:,:H].log().std(1,unbiased=False,keepdim=True).expand(-1,pil.size(1),-1)), -1)
    assert cov.size(-1)==MEMORY
    return cov


def clean(x):return x.asinh().clamp(-9.,9.).float()


def action(g,pil,h0):
    u,_,p,scale=phy.bank(g,-1,pil.device).evidence(pil)
    cost,w=phy.decide(g,pil,h0,details=True)
    diag=phase(phy.bank(g,-1,pil.device),w,p,scale)
    # Compare the estimated reductions at a common pilot-only scale.
    norm=cost[...,4].mean(-1,True).clamp_min(1.e-48)
    return diag,cost/norm[...,None]


def records(g,a,x,y,hist,anchor):
    past=bank(g,a,x,hist,anchor)[0]
    return past


def before(g,a,pil,old,x,y,desc,cost):
    cov=risk(g,old,y,x[...,:27],pil)
    c=cost[...,a,:]
    tag=expand(g,a,pil)
    observation=e.pilot(pil)[1]
    control=cost[...,a,:4]-cost.mean(-2)[...,:4]
    row=torch.cat((observation,tag,desc,c,cov,control),-1)
    assert row.shape[-1]==QINPUT
    return clean(row)


def after(g,a,x,y,q,h0,old,anchor):
    pil=q[...,:27]
    u,v,_=e.pilot(pil)
    values,dyn,delta=bank(g,a,q,h0,anchor)
    _,_,_,ctx=e.ex.features(q,g,a)
    cov=risk(g,old,y,x[...,:27],pil)
    # A common scale based only on the 75 purchased observations.
    scale=(delta[...,None].square()+.000004*e.sq(center(q.double()))).clamp_min(1.e-48).sqrt()
    norm=values/scale.unsqueeze(-2)
    c=center(norm)
    def gram(z):return ((z@z.transpose(-1,-2))/z.size(-1)).flatten(-2)
    basis=e.basis(q.device)
    shape=c@basis
    grams=torch.cat((gram(c),gram(shape[...,1:3]),gram(shape[...,3:])), -1)
    base=torch.cat((v,expand(g,a,pil),ctx.double(),scale.log()-u.log(),
                   e.rms(c[...,0,:]).log()), -1)
    row=clean(torch.cat((base,grams,dyn,cov),-1))
    assert row.shape[-1]==PAID
    return torch.cat((row,norm.flatten(-2).float()),-1),scale
