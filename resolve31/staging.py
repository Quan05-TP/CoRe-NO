"""Score, calibrate and check row isolation of one checkpoint."""
from continuum25 import calibrate as C
from escape30 import stage as S,laws as L
from . import transfer as U,atlas,carrier,coupling
from inverse29.stage import joined,subset
import numpy as np
import torch


def resources(mode,support,device):
    return (L.make(mode,device),atlas.prepare(*support),carrier.init(mode,device),
            coupling.prepare(support))


def context(x,bank):
    raw,memory,guide,spectral=bank
    return (*L.context(x,raw),atlas.collect(x,memory),
            torch.cat([carrier.collect(x,guide),coupling.read(x,spectral)],1))


def transform(net,raw,q,fields,h,lib,style,witness=False):
    value,base,period,estimate,info,mass,*other=U.run(fields,h,lib,style,witness)
    # Column zero always comes from the unmodified neural model.
    diag=torch.cat([fields[0].double(),base,period,estimate,info,mass,
                    h[0][:,:1],h[0][:,2:4],h[13][:,5:6]],1)
    assert diag.size(1)==80
    p=raw.index_copy(1,net.core,value.to(raw))
    return p,q,diag,other


def resolve(net,z,h,lib,style,witness=False):
    return transform(net,*S.fields(net,z),h,lib,style,witness)


def fit(net,x,y,n,h,style):
    raw,q,fields=S.fields(net,x)
    j=slice(0,n)
    lib=U.fit(subset(fields,j),subset(h,j),y[j],style)
    j=slice(n,None)
    p,q,v,_=transform(net,raw[j],q[j],subset(fields,j),subset(h,j),lib,style)
    return lib,p,q,v


def isolator(net,x,moment,reference,bank,style):
    seq=torch.arange(16,-1,-1,device=x.device)
    values=[]
    for j in (seq,seq*0+8,seq[8:9]):
        c=context(x[j],bank)
        out=resolve(net,x[j],c,moment,style)
        diffs=[]
        for a,b in zip(out[:2],reference[:2]):
            diffs.append(float(((a-b[j]).abs()/(1.+b[j].abs())).max()))
        values.append(diffs)
    if not np.isfinite(values).all() or np.max(values)>3.e-4:
        raise ArithmeticError(("composition",values))
    return values


def features(p,v,g):
    rate=v[:,76:77].clamp_min(1.e-18)
    d=p.double()/rate
    r=L.rms(d)
    box=d.view(-1,2,2,2,2).square().mean((2,4)).flatten(1).sqrt()
    net=v[:,:16]/rate
    kernel=v[:,48:64]/rate
    u=v[:,64:72]
    # Distinguish the nearest labeled neighborhood, the magnitude
    # conditional on moving, and the event probability against Hold.
    return torch.cat([g[:,2:5],g[:,9:11]*.39,g[:,2:3].clamp_min(.0001).log()*.35,
              (.012+r).log()*.5,(box+.01).log()*.21,v[:,72:76]*.68,
              L.rms(net-d).asinh()*.5,L.rms(kernel-d).asinh()*.28,
              L.cosine(d,kernel)*.34,L.cosine(d,net)*.47,
              v[:,79:80]*.6,u[:,:1].asinh()*.42,u[:,3:5].asinh(),
              u[:,5:7]*2.7,u[:,7:8].asinh()*.27],1).clamp(-8.,8.)


def calibrate(x,p,q,y,v,g):
    f=features(p,v,g)
    success=C.skill_event(p.double(),y.double())
    subset=torch.where(p.abs().amax(1)>0.)[0]
    if len(subset)<64:raise ValueError("no non-trivial calibration decisions")
    h=f[subset]
    a=success[subset]
    t=C.logistic(torch.cat([h,q[subset,:5].double()],1),a)
    return t,C.support(h),h[::3].contiguous(),a[::3].contiguous(),success.mean(0)


def chance(cal,x,p,q,v,d):
    clf,support,ref,success,rate=cal
    f=features(p,v,d)
    par=C.success(torch.cat([f,q[:,:5].double()],1),clf)
    ratio,inside=C.distance(f,support)
    def estimate(t):
        ds=t.square().sum(1,keepdim=True)+ref.square().sum(1)[None]-2.*t@ref.T
        val,ix=ds.topk(min(160,len(ref)),largest=False)
        w=torch.softmax(-.5*val/.51**2,1)
        freq=(w[...,None]*success[ix]).sum(1)
        weight=.69/(1.+15.*w.square().sum(1,keepdim=True))
        return weight,freq
    lam,freq=joined(estimate(a)for a in f.split(768))
    interp=par+lam*(freq-par)
    possible=C.skill_event(p.double(),p.double())
    far=((v[:,64:65]-2.1)*1.65).sigmoid()
    # Source extrapolation is a reason to move the probability toward
    # one half. Report a version with stronger support discount as well.
    tau=inside[:,None].sqrt()*(1.-.54*far)
    ordinary=.5+tau*(interp-.5)
    safe=.5+tau.square()*(interp-.5)
    return ordinary.clamp(0.,1.)*possible,safe.clamp(0.,1.)*possible,inside,rate


def receipt(z,h):
    return S.receipt(z,h[:15])
