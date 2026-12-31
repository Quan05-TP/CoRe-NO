"""Persistence of directional effects under shift and station matching."""
from pathlib import Path
import sys,torch,numpy as np
from . import proxy84 as p,witness_dev84 as w,near_dev85 as n,rule84 as r
from .registry import table,ar
from .design80 import ctr,rms


def setup(home):
    files=list(sorted((home/"proxy84a").glob("*.json")))
    assert len(files)==24
    for f in files:
        v=ar.get(f)
        panel,g=v["panel"],v["gap"]
        *Q,y=p.read(home/"proxy84a",panel,g,"cpu")
        *a,y2=w.read(home/"outer84a",panel,g,"cpu")
        *b,y3=n.read(home/"outer85a",panel,g,"cpu")
        assert torch.equal(y,y2)and torch.equal(y,y3)
        yield panel,g,Q,a,b,y


def match(x):
    loss,raw,amount,ratio,risk=x
    # Standardize against strength of the signed change, not against
    # unseen energy. Gain per unit change is in [-1,1].
    logerr=(loss+.025).log()
    h=(logerr[:,:,3]-logerr[:,:,0]).median(-1).values
    delta=(logerr[:,:,2]-logerr[:,:,0]).median(-1).values
    z=amount[:,:,0].mean(-1)
    exposure=ratio.log().clamp(-12.,12.)
    return loss[:,:,3].median(-1).values.clamp_max(4.),z,h,delta,exposure


def summarize(home,dest):
    torch.set_num_threads(3)
    by=[]
    all0=[]
    for label,g,x,q1,q2,y in setup(home):
        output,m=r.solve(*x)
        v=ctr(y)
        noise=rms(v)
        hist=x[1][:,:20]
        now=x[1][:,20:]
        old=rms(x[4])*hist
        error=rms(output-v[:,:,None])
        delta=rms(output[:,:,4]-output[:,:,3])
        gain=error[:,:,3]-error[:,:,4]
        a1=match(q1)
        a2=match(q2)
        rho=(gain/delta).clamp(-1.,1.)
        center=r.dot(output[:,:,3],v)
        base=error[:,:,3].sum()/noise.sum()
        trust=m[...,9]
        c=m[...,13]
        f=lambda z:float(z.mean())
        val=dict(panel=label,gap=g,count=len(y),history=float(hist.mean()),
            exterior=f(now)/f(hist),proxy=f(old),target=f(noise)/f(old),
            center=f(center),weighted=float((center*noise).sum()/noise.sum()),
            gain=f(gain)/f(noise),normalized=f(rho),evidence=f(c),near=f(trust),
            ref=float(base),adopt=float(error[:,:,0].sum()/noise.sum()))
        for key,t in zip(("side","pair"),(a1,a2)):
            for k,row in zip(("error","direction","gain","reverse","logscale"),t):
                val[key+"_"+k]=f(row)
            left=t[1].flatten()
            right=rho.flatten()
            z=(left-left.mean())*(right-right.mean())
            cc=z.mean()/(left.std()*right.std()).clamp_min(1.e-25)
            val[key+"_corr"]=float(cc)
        by.append(val)
        print(label,g,*(round(val[k],4)for k in ("normalized","side_direction","pair_direction",
              "pair_corr","pair_error","evidence","near")),flush=True)
    table(dest/"diagnostics.csv",by)
    print("end",flush=True)


if __name__=="__main__":
    job,path=sys.argv[1:]
    summarize(Path(path),Path(job))
