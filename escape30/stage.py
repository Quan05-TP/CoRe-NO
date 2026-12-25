"""Action, witness and reliability calibration with isolated inputs."""
import torch
import numpy as np
from continuum25 import calibrate as C
from . import unify as A, laws as L,coordinates as Z
from .laws import rms
from inverse29.stage import joined,subset


def fields(net,x):
    raw,q,z,v=joined(net.forecast(t)for t in x.split(512))
    return raw,q,(C.core(raw),z,v,q)


def resolve(net,x,history,lib,style,witness=False,already=None):
    raw,q,f=fields(net,x)if already is None else already
    def predict(k):
        return A.transfer(subset(f,k),subset(history,k),lib,style,witness=witness)
    first,nominal,direct,mean,info,weights,signals,*other=joined(
        predict(slice(j,j+512))for j in range(0,len(x),512))
    rate=history[0][:,:1]
    diag=torch.cat((C.core(raw).double(),direct,mean,signals[:,3],info,
                    weights,rate,history[0][:,2:4],history[-2][:,5:6]),1)
    p=raw.index_copy(1,net.core,first.to(raw))
    return p,q,diag,other


def fit(net,x,y,n,history,style):
    raw,q,f=fields(net,x)
    z=slice(0,n)
    lib=A.fit(subset(f,z),subset(history,z),y[z],style)
    j=slice(n,None)
    tail=raw[j],q[j],subset(f,j)
    p,q,v,_=resolve(net,x[j],subset(history,j),lib,style,False,tail)
    return lib,p,q,v


def isolator(net,x,moment,reference,bank,style):
    seq=torch.arange(16,-1,-1,device=x.device)
    values=[]
    for j in (seq,seq*0+8,seq[8:9]):
        c=L.context(x[j],bank)
        out=resolve(net,x[j],c,moment,style)
        diffs=[]
        for a,b in zip(out[:2],reference[:2]):
            err=(a-b[j]).abs()/(1.+b[j].abs())
            diffs.append(err.max().item())
        values.append(diffs)
    assert np.isfinite(values).all()
    if np.max(values)>3.e-4:
        raise ArithmeticError(("composition",values))
    return values


def features(p,v,g):
    # Probability of strict gain versus zero change. Do not mistake
    # the recoverability margin for this probability.
    rate=v[:,76:77].clamp_min(1.e-20)
    r=p.double()/rate
    d=rms(r)
    halves=r.reshape(-1,2,2,2,2).square().mean((2,4)).flatten(1).sqrt()
    diff=rms(v[:,32:48]-v[:,16:32])/rate
    target=rms(p.double()-v[:,16:32])/rate
    m=v[:,64:72]
    alpha=m[:,2:3]
    possible=m[:,4:5]-alpha/(1.-alpha)
    return torch.cat([g[:,2:5],g[:,5:6].log()*.35,g[:,9:11]*.41,
                      (.003+d).log()*.55,(halves+.01).log()*.17,
                      diff.asinh()*.37,target.asinh()*.53,
                      v[:,72:76],v[:,79:80],m[:,:1].asinh()*.52,
                      1.2*m[:,2:6],m[:,6:7].asinh(),possible],1).clamp(-10.,10.)


def calibrate(x,p,q,y,v,g):
    z=features(p,v,g)
    good=C.skill_event(p.double(),y.double())
    # The all-zero forecast cannot strictly improve. Remove deterministic
    # global ties from the probability fit and set p=0 on those queries.
    subset=torch.where(p.abs().amax(1)>0)[0]
    f=z[subset]
    success=good[subset]
    k=torch.cat([f,q[subset,:5].double()],1)
    assert len(f)>100
    return C.logistic(k,success),C.support(f),f[::4].contiguous(),success[::4].contiguous(),good.mean(0)


def chance(cal,x,p,q,v,d):
    clf,support,ref,success,rate=cal
    f=features(p,v,d)
    par=C.success(torch.cat([f,q[:,:5].double()],1),clf)
    ratio,inside=C.distance(f,support)
    def estimate(t):
        dist=t.square().sum(1,keepdim=True)+ref.square().sum(1)[None]-2.*t@ref.T
        w=torch.softmax(-.5*dist/.74**2,1)
        weight=.76/(1.+22.*w.square().sum(1,keepdim=True))
        return weight,w@success
    lam,freq=joined(estimate(a)for a in f.split(768))
    ordinary=par+lam*(freq-par)
    # Report both an interpolation and an extrapolation-sensitive score.
    # Chance thresholds apply only to improvement on the actual output.
    possible=C.skill_event(p.double(),p.double())
    safe=.5+inside[:,None]*(ordinary-.5)
    return ordinary.clamp(0.,1.)*possible,safe.clamp(0.,1.)*possible,inside,rate



def receipt(z,history):
    # 136 extra columns for auditing physical proposals. The witness
    # contains every particle used to form the robust primary output.
    parts=history
    g,per,cycle,shot,rev,flat,sp,col,rig,sc,local,bridge,lock,flag,signal=parts
    fields=(g,cycle,sp[:,:6],sp[:,70:74],sc[:,:3],flag,signal,sp[:,6:22],sp[:,38:54],
            col,bridge,sc[:,3:23])
    a=torch.cat(fields,1)
    assert a.size(1)==136,a.size()
    return a
