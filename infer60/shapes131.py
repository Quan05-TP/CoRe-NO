"""Test the hypothesis of one coherent travelling front in the current measurements.

A shape, center, speed and width imply both the midpoint and measured
change. Eliminate an unknown level and a signed amplitude per channel.
Lagged changes give an additional check on the inferred direction.
The search never compares different measurement requests.
"""
from functools import lru_cache
import torch,numpy as np
from . import shell75 as s,layout74 as l
from .design80 import ctr,rms

D=torch.float64
EPS=1.e-30
NAME=("Joint","NoLevel","NoLag","Wave","Edge","OnlyLevel","Independent","Reverse",
      "Top","Posterior","Fast","Reliable","Aligned","Flat","Strict","Deformed")
INFO=("winner","agreement","direction","event","support","matched","err","consistent","ratio","entropy",
      "mid","dominance","lag","aligned","rms","fitted")


def lattice(g):
    # Arc centers on both sides of the sensor ring. In the infinite-radius
    # limit, take a linear coordinate. Grid search has no system parameters.
    xy=np.vstack((s.sensor(g,0)[0],np.asarray(l.CORE)))+.5
    xy=xy.astype("d")
    for rad in (np.inf,.68*g+1.5,1.55*g+1.,4.*g+1.):
        deg=32
        phi=np.arange(deg)*np.pi*2./deg
        # Offset and width in grid units, signed travel positive along n.
        span=float(g+3)
        count=17
        offs=np.linspace(-span,span,count)
        widths=span*np.array([.068,.11,.176,.28,.47,.75,1.17])
        travel=np.array([-.86,-.27,-.064,.064,.27,.86])
        if np.isinf(rad):phi=phi[:deg//2]
        t,a,width,v=np.meshgrid(phi,offs,widths,travel,indexing="ij")
        t,a,width,v=[z.reshape(-1,1)for z in (t,a,width,v)]
        n=np.hstack((np.cos(t),np.sin(t)))
        if np.isinf(rad):location=n@xy.T
        else:
            center=-rad*n
            location=np.linalg.norm(xy[None]-center[:,None],axis=2)-rad
        u=(location-a)/width
        # The paired increment fixes the scale. Reject hypotheses with
        # negligible change outside the gap.
        for key in range(3):
            def val(z):
                if key==0:return np.tanh(z)
                if key==1:return np.exp(-.5*z*z)
                return z*np.exp(-.5*z*z)
            now=val(u-v*.5)
            prev=val(u+v*.5)
            lag=prev[:,:9]-val(u[:,:9]+1.5*v)
            mid=(now+prev)*.5
            diff=now-prev
            center=lambda z:z-z.mean(-1,keepdims=True)
            M=center(mid[:,:33])
            X=center(diff[:,:33])
            Y=center(diff[:,33:])
            L=center(lag)
            E=lambda w:np.mean(w*w,axis=-1)**.5
            keep=(E(X)>1.e-5)&(E(M)>1.e-5)&(E(L)>1.e-5)
            keep&=(E(Y)<E(X)*8.)
            tags=np.stack([np.full(len(t),key),np.isfinite(rad)+np.zeros(len(t)),
                           v[:,0],E(X)/E(M).clip(1.e-12),E(L)/E(X).clip(1.e-12)],1)
            yield tuple(z[keep]for z in (X,M,L,Y,tags))


class Library:
    def __init__(self,g,device):
        self.xy,self.now,self.old=s.sensor(g,0)
        self.now,self.old=self.now.tolist(),self.old.tolist()
        x,m,v,y,p=[np.concatenate(u,0)for u in zip(*lattice(g))]
        def arr(t):return torch.as_tensor(np.ascontiguousarray(t),device=device,dtype=D)
        def norm(t):return np.sqrt((t**2).mean(1,keepdims=True))
        self.x=arr((x/norm(x)/33).T)
        self.m=arr((m/norm(m)/33).T)
        self.v=arr((v/norm(v)/9).T)
        self.y=arr(y/norm(x))
        # Flip the speed at the same clock. It swaps the endpoints and
        # negates the increment. Its midpoint is invariant.
        self.p=arr(p)
        self.n=len(p)

    def query(self,q):
        now=q[...,self.now].double()
        old=q[...,self.old].double()
        lag=old[:,:9]-q[...,:9].double()
        raw=ctr(now-old)
        mid=ctr((now+old)*.5)
        lag=ctr(lag)
        scale=rms(raw)
        midr=rms(mid)
        lagr=rms(lag)
        def projected(z,r,op):return ((z/r[:,None])@op).clamp(-1.,1.)
        a=projected(raw,scale,self.x)
        b=projected(mid,midr,self.m)
        c=projected(lag,lagr,self.v)
        kind,curve,speed,ratio,sign=self.p.T
        log=lambda x:x.clamp_min(EPS).log().clamp(-60.,60.)
        mismatch=(log(scale/midr)[:,None]-log(ratio)).abs()
        prior=(log(lagr/scale)[:,None]-log(sign)).abs()
        # Do not allow a good midpoint fit to dominate a poor change fit.
        def like(z):return -torch.log((1.-z.square()).clamp_min(0.)+.0035)
        cur=like(a)
        pos=like(b)
        late=like(c)
        coherence=a*b
        vel=a*c
        simple=10.*cur
        match=simple+6.5*pos+3.8*coherence-1.35*mismatch
        move=(3.1*late+1.8*vel-.82*prior)
        joint=match+move
        shape=joint-joint.amax(1,True)
        idx=joint.argmax(1,True)
        def extract(x):return x.gather(1,idx).squeeze(-1)
        def field(logit,temperature=1.):
            return (torch.softmax(logit*temperature,1)*a)@self.y
        chosen=extract(a)[:,None]*self.y[idx[:,0]]
        z=field(joint)
        q0=field(match)
        x0=field(simple+move)
        no=field(simple)
        soft=field(joint,.48)
        wave=field(joint.masked_fill(kind==0.,-torch.inf))
        edge=field(joint.masked_fill(kind!=0.,-torch.inf))
        independent=field(simple+6.5*pos+3.1*late)
        reverse=field(match+3.1*late-1.8*vel-.82*prior)
        level=field(9.*pos+5.*coherence)
        flat=field(joint.masked_fill(curve>0.,-torch.inf))
        arc=field(joint.masked_fill(curve==0.,-torch.inf))
        fast=field(joint.masked_fill(speed.abs()<.3,-torch.inf))
        ps=shape.softmax(1)
        entropy=-(ps*ps.clamp_min(1.e-30).log()).sum(1)
        # Bound leverage and reject when continuation depends on incompatible shapes.
        rms2=ps@(self.y.square().mean(-1))
        agree=(rms(z).square()/(rms2+EPS)).clamp(0.,1.)
        axis=extract(coherence)
        phase=extract(vel)
        fit=extract(a).square()
        bg=extract(b).square()
        early=extract(c).square()
        dev=extract(mismatch)
        consistency=(1.+.19*dev.square()+.3*extract(prior).square()).reciprocal()
        def rate(u,p,q):return ((u-p)/(q-p)).clamp(0.,1.)
        valid=rate(fit,.69,.96)*rate(bg,.57,.93)*rate(axis,.54,.92)*rate(agree,.3,.89)
        gate=valid*rate(phase,.2,.9)*consistency
        conf=gate*rate(fit,.91,.995)*rate(bg,.89,.995)*rate(early,.65,.97)
        out=torch.stack((z,x0,q0,wave,edge,level,independent,reverse,chosen,soft,fast,z*gate[:,None],
                    z*valid[:,None],flat,z*conf[:,None],arc),1)
        out=ctr(out)*(1.7/rms(out)).clamp_max(1.)[...,None]*scale[:,None,None]
        rawdiag=torch.stack((fit,agree,axis,phase,valid,gate,dev,consistency,log(scale/midr),
                    entropy,bg,ps.amax(1),early,conf,rms(z),log(scale)),1)
        assert rawdiag.isfinite().all()and out.isfinite().all()
        return out,rawdiag


@lru_cache(None)
def bank(g,device):return Library(g,device)


def run(q,g,chunk=32):
    op=bank(g,q.device)
    scores=[op.query(v)for v in q.flatten(0,1).split(chunk)]
    return tuple(torch.cat(x).unflatten(0,tuple(q.shape[:2]))for x in zip(*scores))
