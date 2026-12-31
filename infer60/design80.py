"""Features for a paired reader of full exterior records.

Build all competing intervention banks in the same call so their inputs,
spectral fits and opportunity to exploit historical tasks are comparable.
No simulation or data loader is reachable from this inference interface.
"""
import torch,numpy as np
from . import triple80 as dyn,flow80 as f,layout74 as l,cov79 as cv
from . import adapt74 as base,shell75 as s,network80 as n

D=torch.double
EPS=1.e-60
ITS=24
MODES=("Transfer","Reciprocal","Reversed","Pair","NoTransfer")
KINDS=("Raw","Local","Joint","Regularized","Damped","Wide","LocalWide","Pool","PoolWide")
COMMON=("Pure79","Round","Now","Past","AKR","Adaptive","Zero")
NAMES=KINDS+COMMON
K=len(NAMES)


def ctr(x):return x-x.mean(-1,True)


def rms(x):return x.square().mean(-1).clamp_min(EPS).sqrt()


def unit(x):return x/rms(x)[...,None]


def dot(a,b):return (a*b).mean(-1)


def logratio(a,b):return (a.clamp_min(1.e-30).log()-b.clamp_min(1.e-30).log()).clamp(-9.,9.)


def near(x,g):
    sites=s.sensor(g,0)[0]
    dist=np.linalg.norm(sites[:,None]-sites[None],axis=-1)
    ix=np.argsort(dist,axis=1)[:,1:3]
    y=x[...,ix]
    return y-x[...,None]


def signature(q,g):
    m,d,a=dyn.given(q,g)
    past=ctr(q[...,9:18].double()-q[...,:9].double())
    cd=ctr(d[...,:9])
    rho=dot(unit(past),unit(cd))
    local=near(d,g)
    rel=rms(d)
    # Spatial correlation, signed temporal coherence and concentration.
    def tail(v):
        x=unit(v)
        return x.pow(4).mean(-1).log1p()
    features=[logratio(rms(m),rel),logratio(rms(a),rel),
              logratio(rms(cd),rel),logratio(rms(past),rms(cd)),
              dot(unit(m),unit(d)),rho,tail(d),tail(m),tail(a),
              logratio(rms(local.flatten(-2)),rel),
              logratio(rms(near(m,g).flatten(-2)),rms(m))]
    return torch.stack(features,-1),rel


def history_stats(h,g):
    m,d,a=dyn.channel(h,g)
    def stats(u):
        z=u.unflatten(1,(4,5))
        x,y=z[:,:,:-1],z[:,:,1:]
        c=dot(unit(x),unit(y))
        return [c.mean((1,2)),c.std((1,2)),logratio(rms(y),rms(x)).mean((1,2)),
                rms(z).log().std((1,2))]
    s0=stats(m)+stats(d)+stats(a)
    # Variability of the signed relation within and across locations.
    r=dot(unit(m),unit(d)).unflatten(1,(4,5))
    s0.extend((r.mean((1,2)),r.mean(2).std(1),r.std(2).mean(1)))
    return torch.stack(s0,-1)


def cap(p,amp,ratio=1.3):
    return p*((amp[...,None]*ratio/rms(p)).clamp_max(1.))[...,None]


def proposals(z,w,q,g):
    # z has shape [history or query, scale, intervention, regularizer, target].
    a=z.transpose(-4,-3)
    x=a[...,0,0,:]
    u=a[...,1,0,:]
    j=a[...,2,0,:]
    r=a[...,2,1,:]
    d=a[...,2,2,:]
    # All variants have a matched menu, including identical adaptive
    # current-only estimates. A separate reference uses no midpoint data.
    ak=ctr(base.akr(q,g,0))
    sel=torch.stack((x,u,j,r,d,a[...,0,1,:],a[...,1,1,:],
                     .5*(x+r),.5*(u+d)),-2)
    extra=torch.cat((w,ak.unsqueeze(-2),.5*(ak+w[...,0,:]).unsqueeze(-2),
                     torch.zeros_like(ak).unsqueeze(-2)),-2)
    return torch.cat((sel,extra.unsqueeze(-3).expand(*sel.shape[:-2],len(COMMON),16)),-2)


def pack(h,q,g,it=ITS):
    field,old,var,meta=dyn.crossfit(h,q,g,it)
    x,y=l.gather(h,g)
    x=x[:,:,0]
    law=cv.bank(g,h.device)
    support=law.support(h)
    hold=(support.sum(1,True)-support)/3.
    hist=law.predict(0,x,hold.repeat_interleave(5,1))
    now=law.predict(0,q,support.mean(1,True))
    hraw=proposals(old,hist,x,g)
    qraw=proposals(field,now,q,g)
    f0,m=signature(x,g)
    f1,r=signature(q,g)
    hx=cap(hraw,m[...,None])
    qx=cap(qraw,r[...,None])
    # No query pair ever enters any reduction over time.
    target=ctr(y)
    costs=rms(hx-target[:,:,None,None])
    scale=rms(target)
    den=scale.sum(1).clamp_min(1.e-30)
    loss=costs.sum(1)/den[:,None,None]
    block=costs.unflatten(1,(4,5)).sum(2)/scale.unflatten(1,(4,5)).sum(2).clamp_min(1.e-30)[:,:,None,None]
    # Episode-specific historical loss at similar exterior signals.
    d2=((f1[:,:,None]-f0[:,None])/(.35+f0.std(1)[:,None,None])).square().mean(-1)
    weight=(-1.1*d2).softmax(-1)
    local=torch.einsum("bti,bimn->btmn",weight,costs)/(weight@scale[...,None]).clamp_min(1.e-30)[...,None]
    zz=history_stats(h,g)
    # Mask the signed diagnostic for all arms. The ablations can still
    # identify movement from the original packet and the exterior inputs.
    context=torch.cat((f1,(f1-f0.mean(1,True))/(.35+f0.std(1,keepdim=True)),
                    logratio(r,m.mean(1,True)).unsqueeze(-1),
                    torch.cat((zz,meta[:,2:4].log(),r.new_full((len(r),1),(g-9.)/5.)),
                              -1)[:,None].expand(-1,q.size(1),-1)),-1)
    qnorm=qx/r[:,:,None,None,None]
    a0=loss[:,None].expand_as(local)
    spread=block.std(1)[:,None].expand_as(local)
    sc=scale[:, :,None,None]
    cov=dot(hx,target[:,:,None,None]).sum(1)
    sd=(hx.square().mean(-1)+.015*sc.square()).sum(1)
    gain=(cov/sd.clamp_min(EPS)).clamp(-.5,1.5)
    gain=gain[:,None].expand_as(local)
    size=rms(qnorm)
    energy=rms(qraw)/r[:,:,None,None]
    gram=(qnorm@qnorm.transpose(-1,-2))/16.
    metrics=torch.stack((a0,local,spread,gain,size,energy),-1)
    # DC is treated separately. A full signed estimate is required so
    # zero remains an honest comparator even when contrasts are quiet.
    loc=base.increments(q,g,0)
    DC=loc.mean(-1)
    return qnorm,r,context,metrics,gram,DC,meta,var
