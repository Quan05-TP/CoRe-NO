"""A finite, fully specified conditional experiment with the same exterior under every law.

Use the six public synthetic witness panels. For each trace x, select
one of four forward laws and a displacement on its compatible section.
The evaluation law itself is specified here. This is a testbed for
recoverability decisions, separate from all external benchmark scoring.
"""
from pathlib import Path
import sys,json,time
import numpy as np
from . import radau as R,sphere as S,bank as B
from ..h19 import separation as F,uncertainty as U

def scenarios(center,rho,maps,seed,draws=16):
    # Antithetic samples from each section. Every point in its image
    # is an actual response within the energy ball for the same x.
    rng=np.random.default_rng(seed)
    z=S.unit(rng.normal(size=(*rho.shape,draws,maps.shape[-1])))
    points=np.einsum("nkdj,kij->nkdi",z,maps)*rho[:,:,None,None]
    y=np.concatenate([center[:,:,None]+points,center[:,:,None]-points],2)
    return y.reshape(len(rho),-1,maps.shape[1])

def weights(n,draws,kind):
    p=np.full((n,4,2,draws),1./(8*draws))
    if kind=="tilted":p*=np.array([.1,.3,.6,3.])[None,:,None,None]
    elif kind=="front":p[:,:,0]*=1.92;p[:,:,1]*=.08
    elif kind!="flat":raise ValueError(kind)
    return p.reshape(n,-1)

def moments(y,w):
    return (B.rms(y)*w).sum(1)

def loss(y,w,a):
    return (B.rms(y-a[:,None])*w).sum(1)

def median(y,w,n=200):
    a=np.einsum("nj,njk->nk",w,y)
    for i in range(n):
        t=w/B.rms(y-a[:,None]).clip(1.e-11)
        d=np.einsum("nj,njk->nk",t/t.sum(1,keepdims=True),y)
        if np.max(np.abs(d-a))<1.e-11:return d
        a=d
    return a

def compare(y,w,wtest,ratio,steps=10):
    t=moments(y,w)
    r=t*ratio
    p=R.population(y,r,w)
    u=R.directions(p)
    e=R.envelope(p,u)
    # Only these moments are used to select the deployed decision.
    g=S.no_improvement(p,steps=steps)
    truth=moments(y,wtest)
    summary=dict(inactive=(g[0]<-1.e-8).mean(),inconclusive=((g[0]>=-1.e-8)&(e["lower"].max(1)<=0)).mean(),
                 dual_gap=float((g[0]-g[1]).max()))
    # Full posterior computation is reserved for evaluation.
    exact=R.actual(y,r,wtest,u)
    if np.array_equal(w,wtest):
        if (exact<e["lower"]-1.e-10).any()or(exact>e["upper"]+1.e-10).any():
            raise ValueError("moment identity")
        if (exact[g[0]<-1.e-8]>1.e-10).any():raise ValueError("inactive")
    for label,lo,hi in (("radau","lower","upper"),("old","second_low","second_high")):
        a=e[lo]
        i=np.arange(len(a))
        j=a.argmax(1)
        gain=a[i,j]
        execute=gain>0.
        actual=exact[i,j]
        gvalue=np.maximum(gain,0.)
        m=exact.max(1).clip(0.)
        summary[label]=dict(accept=execute.mean(),guarantee=100*gvalue.sum()/truth.sum(),
            gain=100*(actual*execute).sum()/truth.sum(),
            width=100*(e[hi]-e[lo]).mean()/truth.mean(),
            failed=np.mean((actual<0)&execute),missed=np.mean((~execute)&(m>0)),
            overclaim=np.mean(((gain-actual)>1.e-9*truth)&execute),
            best_gain=100*m.sum()/truth.sum())
    return summary

def study(draws=12):
    names=("Twelve","Thermal1Now")
    cases={}
    for j,name in enumerate(names):
        for i,((kind,dt),x)in enumerate(zip(U.PANELS,np.split(U.histories()[name],3))):
            key=f"{name}/{kind}/{dt}"
            ops=F.operators(kind,name,dt)
            c,r,G=F.sections(ops,x)
            y=scenarios(c,r,G,71171+61*i+1031*j,draws)
            if not np.isfinite(y).all():raise ValueError("section")
            # Scaling per query cancels in gain and makes tolerances relative.
            scale=B.rms(y).mean(1)
            y=y/scale[:,None,None]
            w=weights(len(x),draws,"flat")
            med=median(y,w)
            gain=100*(1.-loss(y,w,med).mean())
            mean=np.einsum("nj,njk->nk",w,y)
            average=100*(1.-loss(y,w,mean).mean())
            result=dict(median=gain,average=average,n=len(y),members=y.shape[1])
            for regime in ("flat","tilted","front"):
                actual=weights(len(x),draws,regime)
                details=[compare(y,w,actual,u)for u in (.04,.15,.35,.65,1.,1.65)]
                result[regime]=details
                avg=lambda k:np.mean([v["radau"][k]for v in details])
                old=np.mean([v["old"]["width"]for v in details])
                unused=np.mean([v["inactive"]for v in details])
                print(key,regime,*np.round([gain,average,avg("gain"),avg("width"),old,
                     100*avg("accept"),100*avg("failed"),100*avg("overclaim"),100*unused],4),flush=True)
            cases[key]=result
    return cases

if __name__=="__main__":
    out=study()
    with open(sys.argv[1],"x",encoding="utf8")as f:json.dump(out,f,allow_nan=False,indent=1)
