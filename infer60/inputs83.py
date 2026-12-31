"""Trajectory-specific regression on exterior conditional innovations.

Keep history, current packet and labels separate. Produce the literal
same input tensor for every trained architecture. A reference surface
is re-estimated by deleting the complete physical corner that supplies
each historical response. Query rows do not affect this surface.
"""
from functools import lru_cache
import torch,numpy as np
from . import layout74 as l,cov79 as cv,adapt74 as ak,network80 as n
from . import mixture81 as base, generator81 as gen, chart81 as ch
from .design80 import ctr,rms

SPACE=("Oriented","Isotropic","Present","Past","AKR","Zero")
K=len(SPACE)
# d, m, lag, curvature. The remaining scalars are robust context.
S=(33,33,9,9)
MEAS=sum(S)
CTX=14
Q=MEAS+CTX+16*K
FEAT=21*Q+20*16
EXTRA=18


def limit(v,s,maxratio):
    return v*(maxratio*s/rms(v)).clamp_max(1.)[...,None]


@lru_cache(None)
def orbits():
    table=ch.table(14)
    assert np.array_equal(table,ch.table(4))
    idx,used=[],0
    for a in S:
        ix=table[:,:a]
        assert np.all(ix<a)
        idx.append(used+ix)
        used+=a
    return np.concatenate(idx,axis=1),table[:,81:]-81


def extract(q,g):
    m,d=gen.packet(q,g)
    lag=q[...,9:18].double()-q[...,:9].double()
    v=ctr(d)
    w=ctr(m)
    a=ctr(lag)
    diff=ctr(d[...,:9])-a
    mean=d.mean(-1)
    r=rms(v)+.025*rms(a)+.012*rms(d)
    s=rms(w)+.012*r
    t=rms(a)+.025*r
    b=rms(diff)+.045*r
    signed=torch.cat((v/r[...,None],w/s[...,None],a/t[...,None],diff/b[...,None]),-1)
    def ratio(x,y):return (x.log()-y.log()).clamp(-12.,12.)
    def kurt(x):return (x**4).mean(-1).log1p()
    def corr(x,y):return (x*y).mean(-1)/(rms(x)*rms(y))
    def local(x):
        # Pilot ring, excluding the asymmetric station from local differences.
        delta=x[...,:8:2]-x[...,1:8:2]
        return ratio(rms(delta),rms(x))
    ev=torch.stack((torch.full_like(r,(g-9)/5.),ratio(r,s),ratio(t,r),ratio(b,r),
        corr(a,ctr(v[...,:9])),corr(w,v),kurt(v/r[...,None]),kurt(w/s[...,None]),
        local(w),local(v),ratio(rms(ctr(v[...,:9])),r),ratio(rms(ctr(w[...,:9])),s),
        (mean.abs()/r).asinh(),ratio(r,rms(ctr(q.double())))),-1)
    return signed,ev,r


def compose(h,q,g):
    x,y=l.gather(h,g)
    x=x[:,:,0]
    t=torch.cat((x,q),1)
    z,e,r=extract(t,g)
    bank=cv.bank(g,h.device)
    score=bank.support(h)
    omit=((score.sum(1,True)-score)/3.).repeat_interleave(5,1)
    present=score.mean(1,True).expand(-1,q.size(1),-1)
    prior=torch.cat((omit,present),1)
    spatial=bank.predict(0,t,prior)
    simple=ctr(ak.akr(t,g,0))
    U=torch.cat((ctr(spatial),simple[...,None,:],torch.zeros_like(simple[...,None,:])),-2)
    B=limit(U,r[...,None],2.)/r[...,None,None]
    row=torch.cat((z,e,B.flatten(-2)),-1)
    # The 16 actual changes at the proxy centers all belong to the
    # exterior history. At the query the corresponding values are absent.
    v=limit(ctr(y),r[:,:20],2.)/r[:,:20,None]
    hist=torch.cat((row[:,:20].flatten(1),v.flatten(1)),1)
    raw=torch.cat((hist[:,None].expand(-1,q.size(1),-1),row[:,20:]),-1)
    assert raw.shape==(*q.shape[:2],FEAT)
    return raw.float(),r[:,20:]


def read(features):
    n=len(features)
    u=features[:,:Q*20].reshape(n,20,Q)
    x=torch.cat((u,features[:,None,-Q:]),1)
    y=features[:,Q*20:-Q].reshape(n,20,16)
    return x[:,:,:MEAS],x[:,:,MEAS:MEAS+CTX],x[:,:,MEAS+CTX:].reshape(n,21,K,16),y


def rows(h,q,g,y):
    t,s=compose(h,q[:,None],g)
    u=y.double()
    a=torch.maximum(s,rms(u)[:,None]/12.)
    return torch.cat((t[:,0],(ctr(u)/a).float(),(s/a).float(),
                       torch.full_like(a,g,dtype=torch.float)),1)


def lossvec(pred,t):
    x=t[:,FEAT:FEAT+16]-pred*t[:,-2:-1]
    return (x.square().mean(-1)+.000005).sqrt()


def loss(model,batch,unused):return lossvec(model(batch[:,:FEAT]),batch).mean()


def evaluate(model,data):
    with torch.no_grad():
        z=torch.cat([lossvec(model(x[:,:FEAT]),x)for x in data.split(256)])
    assert torch.isfinite(z).all()
    k=base.older.TOTAL
    ans=[]
    for g in l.GAPS:
        hit=data[:,-1]==g
        ans.extend((float(z[:k][hit[:k]].mean()),float(z[k:][hit[k:]].mean())))
    return ans
