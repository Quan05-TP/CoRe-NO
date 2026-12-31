"""Directional decision functions for centered unsquared patch RMS.

All response projections use a single observation record. No fitted
standardization, clipping rule or reference value uses a test outcome.
"""
from functools import lru_cache
import torch,numpy as np
from . import layout74 as l,inputs83 as z,shell75 as s
from .design80 import ctr,rms
from . import batch141 as b

EPS=1.e-28


def dot(x,y):return (x*y).mean(-1)


def unit(x):return x/rms(x)[...,None]


def ratio(a,b):return (a.clamp_min(EPS).log()-b.clamp_min(EPS).log()).clamp(-8.,8.)


def gradient(x,d):
    size=rms(d)
    r=rms(x)
    p=dot(x,d)
    return torch.where(r>EPS,p/r,size)


def score(x,d,u):
    # Exact gain in unsquared RMS and right derivative of the loss.
    r=x-d*u[...,None]
    return rms(x)-rms(r),gradient(-r,d)


def equalangle(x,y):return dot(unit(x),unit(y)).clamp(-1.,1.)


@lru_cache(None)
def vectors(g,device):
    xy=s.sensor(g,0)[0]+.5
    x=np.asarray(l.CORE)+.5
    def normalize(v):return v/np.sqrt(np.mean(v**2))
    def polynomial(a):
        x,y=a.T
        e=[x,y,x*y,x*x-y*y,x*x+y*y]
        return np.asarray([normalize(u-u.mean())for u in e])
    R=polynomial(xy)
    U=polynomial(x)
    return tuple(torch.as_tensor(k,device=device,dtype=torch.double)for k in (R,U))


def measure(q,g):
    _,i,j=s.sensor(g,0)
    h=q[...,i].double()
    x=q[...,j].double()
    a=x[...,:9]-q[...,:9].double()
    d=h-x
    c=ctr(d)
    p=ctr(h+x)*.5
    ext=rms(c)+.025*rms(ctr(a))+.012*rms(d)
    return c,p,ctr(a),ext


def profile(x,g):
    c,p,a,e=measure(x,g)
    R,U=vectors(g,x.device)
    stats,ctx,size=z.extract(x,g)
    def feature(t):return unit(t)@R.T/33.
    return torch.cat((ctx,feature(c),feature(p)), -1),stats,e


def scalar_adjust(x,y,cap=1.75):
    # One coefficient for the exterior RMS-sum objective, across all proxy
    # sites and times. Solve the scalar geometric median derivative.
    zero=x[:,0,...,0]*0.
    lo=zero
    hi=zero+cap
    for _ in range(13):
        w=(lo+hi)/2
        side=gradient(x*w[:,None,...,None]-y,x).sum(1)
        lo=torch.where(side<0.,w,lo)
        hi=torch.where(side<0.,hi,w)
    return .5*(lo+hi)

# All candidate fields and historical inputs can be recomputed from one
# instrument, without observing a single element of the hidden patch.
QUICK=("AKR","Kriging","Trace","TraceJ0","Zero")
BANK=("Wiener","Local","Shift","Wide","OnlyPast","Long","Aniso","Euclid")
LABELS=("H53",)+QUICK+tuple("K"+n for n in BANK)


def candidates(prior,traces,bank):
    return ctr(torch.cat((prior[:,:,None],traces[:,:,[b.CLASSES.index(k)for k in QUICK]],
                           bank[:,:,[b.kr.NAMES.index(k)for k in BANK]]),2))


def evidence(h,q,g,prior,traces,bank):
    grid,out=l.gather(h,g)
    x=torch.cat((grid[:,:,0],q),1)
    y=ctr(out.double())
    sampling,obs,e=profile(x,g)
    n,t=len(h),q.size(1)
    def clip(r):return torch.minimum(r,r.new_tensor(1.e4))
    size=e[:,20:]
    raw=candidates(prior,traces,bank)
    # The spatial proposals of H53 and the calibrated kernels have
    # separate physical scales. Do not replace the H53 estimate by one
    # with clipped amplitude before forming a difference.
    scale=(e+.07*rms(raw[:,:,0])).clamp_min(EPS)
    val=raw/scale[...,None,None]
    u=val[:,:20]
    target=y/scale[:,:20,None]
    now=val[:,20:]
    denom=rms(target).sum(1)[:,None,None]+1.e-15
    norm=scale[:,20:]
    ref=u[:,:,:1]
    residual=target[:,:,None]-ref
    direction=u-ref
    here=now-now[:,:,:1]
    index=b.TEACH
    # Smoothness affinities and oriented chart affinities. The unmatched
    # landmark is suppressed inside the chart comparison alone.
    d=sampling[:,20:,:14,None]-sampling[:,:20,:14].transpose(-1,-2)[:,None]
    dist=d.clamp(-4.,4.).square().mean(2)
    p=obs.clone()
    p[...,[8,41,74,83]]=0.
    chart,dst=z.orbits()
    order=torch.as_tensor(chart,device=q.device)
    basis=torch.as_tensor(dst,device=q.device)
    coeff=p.new_tensor([1.]*33+[.71]*33+[.67]*9+[.31]*9)
    proj=unit(p*coeff)
    rot=proj[:,:20][:,:,order]
    sim=torch.einsum('bte,bmae->btma',proj[:,20:],rot)/proj.size(-1)
    affinity=sim.square().amax(3)
    logits=-dist+.65*ratio(e[:,20:,None],e[:,None,:20]).abs().neg()+2.5*affinity
    local=logits.softmax(-1)
    # True spatial cost in each of four leave-corner proxy blocks.
    err=rms(target[:,:,None]-u)
    loss=err.sum(1)[:,None,:]/denom
    gap=rms(residual)-err
    # First variation of the *unsquared* patch score towards each
    # candidate. Positive values favor departure. A zero residual has
    # right derivative ||direction||, so its preference is negative.
    first=-gradient(-residual,direction)
    length=rms(direction)
    def weighted(k):return (local@k)/((local@rms(target)[...,None])+1.e-12)
    def split(k):
        m=k.unflatten(1,(4,5)).sum(2)
        return m/(rms(target).unflatten(1,(4,5)).sum(-1)[...,None]+.02*denom+1.e-12)
    blocks=split(gap)
    flow=split(first)
    p0=split(length)
    history=torch.stack(torch.broadcast_tensors(
        torch.log1p(clip(loss)),torch.log1p(clip(weighted(err))),
        blocks.mean(1,True),blocks.amin(1,True),blocks.amax(1,True),blocks.std(1,keepdim=True),
        flow.mean(1,True),flow.amin(1,True),flow.amax(1,True),flow.std(1,keepdim=True),
        weighted(first),weighted(gap),weighted(length),p0.mean(1,True),
        equalangle(target[:,:,None],u).mean(1,True),
        local@equalangle(target[:,:,None],u),
        lognorm(rms(u)).mean(1,True),lognorm(rms(now)),
        lognorm(rms(here)),equalangle(now,now[:,:,:1]),
        equalangle(now,now[:,:,LABELS.index("KWiener"):LABELS.index("KWiener")+1]),
        # Evidence for the inner product between the proposed direction
        # and the actual measured exterior residual in aligned charts.
        ),-1)
    # Rotate each historic residual and proposal together. Reflection,
    # source sign and kernel attitude are inferred from measured sites.
    pattern=(sim.abs()*7.-dist[...,None])
    w=pattern.flatten(2).softmax(-1).unflatten(-1,(20,8))
    signed=w*sim.sign()
    obsdir=(unit(residual[:,:,0])[:,:,basis])
    drift=torch.einsum('btma,bmar->btr',signed,obsdir)
    quality=equalangle(drift[:,:,None],here)
    h0=sampling[:,:20,:14].mean(1,True)
    common=torch.cat((sampling[:,20:,:14],(sampling[:,20:,:14]-h0).abs(),
       torch.stack((ratio(size,e[:,:20].mean(1,True)),dist.amin(2),
         affinity.amax(2),rms(drift),local.square().sum(-1),sim.abs().amax((2,3)),
         rms(now[:,:,0]),rms(now[:,:,LABELS.index("KWiener")])), -1)),-1)
    info=torch.cat((history,quality[...,None],(dot(drift[:,:,None],here))[...,None]),-1)
    assert info.shape==(n,t,len(LABELS),23) and common.shape==(n,t,36)
    return now,info.clamp(-5.,5.),common.clamp(-8.,8.),norm,drift


def lognorm(v):return (1.+6.*v).log()


def softmaxselect(value,logit):
    return (value*logit.softmax(-1)[...,None]).sum(2)


def estimate(h,q,g,prior,traces,bank):
    now,info,ctx,norm,drift=evidence(h,q,g,prior,traces,bank)
    estimators={"H53":now[:,:,0]}
    for n in ("Kriging","KWiener","KOnlyPast","KLocal"):
        estimators[n]=now[:,:,LABELS.index(n)]
    loss=info[...,0].exp()-1.
    local=info[...,1].exp()-1.
    shift=ctx[...,28].abs()
    trust=(-.4*shift-.5*ctx[...,29]).exp()
    for j,coefficient in enumerate((4.,14.,40.)):
        estimators[f"Vote{j}"]=softmaxselect(now,-coefficient*loss)
        estimators[f"Near{j}"]=softmaxselect(now,-coefficient*local)
        ref=loss.clone()
        ref[...,0]-=.025+.065*(1.-trust)
        estimators[f"Anchor{j}"]=softmaxselect(now,-coefficient*ref)
    estimators["Argmin"]=now.gather(2,loss.argmin(2)[...,None,None].expand(-1,-1,1,16))[:,:,0]
    for v in (0.,.15,.5,1.):
        x=info[...,6]-v*info[...,9]
        y=info[...,2]-v*info[...,5]
        logit=20.*(x.minimum(2.*y))
        change=softmaxselect(now-now[:,:,:1],logit)
        chosen=(x.minimum(2.*y)).amax(2)
        estimators[f"Support{v}"]=now[:,:,0]+change*(chosen/(chosen.abs()+.033))[...,None]
    out=ctr(torch.stack(list(estimators.values()),2))*norm[...,None,None]
    return tuple(estimators),out
