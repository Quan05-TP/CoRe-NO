"""Inference pipeline for the unknown initial-state solver and fixed controls."""
from pathlib import Path
import sys,time,numpy as np,torch
from . import movie94 as m
from .registry import save,table,ar
from .design80 import ctr,rms

# The first and third dictionaries change an assumed domain, without
# receiving its true size. The second explicitly matches the
# domain of the analytic stress test. The third changes the assumed size
# the other way. All have exactly the same number of candidate modes.
LENGTH=(144.,160.,176.)
MODE=980
STEPS=7
FINAL=3
FLOOR=1.e-6
CANDIDATES=("Movie","Packet","Vote","Checked","Initial","NoInitial")
META=m.META+("profile",)
CASES=tuple(f"{k}{int(r)}"for r in LENGTH for k in CANDIDATES)
PASS=("Selected","ModelAverage","SensorMatch","ForecastMatch","Masked","Prior",
      "Ablate","Checked","Cautious","Independent","Shape","Spread","Variance","Predictive")
NAMES=CASES+PASS


def apply(h,q,g,length,modes=MODE,steps=STEPS,final=FINAL):
    book=m.basis(g,h.device,length)
    item=book.train(h,modes=modes,steps=steps,floor=FLOOR)
    best=book.choose(item)
    z,v=book.predict(best,q,refine=final)
    P=best['law'].to(h.dtype)[:,None].expand_as(v[...,0])
    return z,torch.cat((v,P[...,None]),-1)


def grade(z,v):
    # Select an observation model using the final block and the marginal
    # likelihood of the paid packet. Amplitude and clock uncertainty can
    # invalidate the update even for a confident phase measurement.
    ok=v[...,4]
    u=v[...,8]
    peak=v[...,14]
    s=v[...,3]
    shape=v[...,10]
    loss=(.20*(s+.00001).log()+.30*(ok+.001).log()+.50*(u+.00005).log()-
          .08*peak.log()+.5*(shape-1.8).clamp(0.,3.))
    prob=(-7.*loss).softmax(-1)
    a=loss.argmin(-1)
    def take(x,k):return x.gather(2,k[...,None,None].expand(*k.shape,1,x.size(-1))).squeeze(2)
    pred=z[...,0,:]
    base=z[...,6,:]
    avg=(pred*prob[...,None]).sum(2)
    best=take(pred,a)
    control=take(base,a)
    conditional=take(z[...,3,:],a)
    invert=take(z[...,5,:],a)
    entry=take(v,a)
    previous=take(pred,ok.argmin(-1))
    measurement=take(pred,u.argmin(-1))
    uncertainty=(prob*rms(pred-avg[:,:,None])).sum(-1)
    g0=entry[...,13:14]
    g1=entry[...,14:15]
    active=((entry[...,4]<.68)&(entry[...,8]<.026)&(entry[...,14]>.4)&
                 (entry[...,10]<2.45))[...,None]
    cautious=(1./(1.+(entry[...,4:5]/.32)**2+(entry[...,8:9]/.013)**2))*g1
    calibrated=(1./(1.+(entry[...,19:20]/.38)**2))*g1
    ev=take(pred,v[...,24].argmax(-1))
    variants=(best,avg,measurement,previous,best*active,control,invert,
              torch.where(active,best,control),cautious*best,conditional,
              g0*best+(1.-g0)*control,avg*g1,calibrated*best,ev)
    short=z[...,[m.NAMES.index(k)for k in CANDIDATES],:].flatten(2,3)
    out=torch.cat((short,torch.stack(variants,-2)),-2)
    details=torch.cat((entry,prob,a[...,None],uncertainty[...,None],active,cautious,calibrated),-1)
    assert out.size(-2)==len(NAMES)
    return out,details


def read(h,q,g,batch=1,lengths=LENGTH):
    records=[]
    for a,b in zip(h.split(batch),q.split(batch)):
        z,v=map(lambda x:torch.stack(x,2),zip(*(apply(a,b,g,length)for length in lengths)))
        records.append((z,v))
    z,v=map(torch.cat,zip(*records))
    return z,v
