"""Transfer filter, selected on the opened studies only.

The transfer score measures the consistency of a spectrally signed
response with the exterior recordings. All variants share a full fit,
candidate count, output scale and deletion split.
"""
import torch
from . import design80 as d
from .design80 import rms,ctr,EPS

ARMS=("Selective","Unsigned","Inverted","LagHidden","Separable","NoGate","NoHistoryGate",
      "NoDirectionGate","Common","Exterior","Smooth","Limit","Power","Mild","Sparse","Cautious")


def value(qnorm,scale,context,metrics,gram,DC,meta,var):
    hist,local,scatter,gain,size,energy=metrics.unbind(-1)
    reference=scale[...,None,None]
    match=.8*(hist+.05).log()+.2*(local+.05).log()
    J=hist.size(-1)
    prior=hist.new_tensor([1./9]*9+[.25]*4+[.50,.50,1.]).log()
    common=torch.arange(J,device=hist.device)>=9
    logit=-23.*match+prior
    # For the DC use the average of actual measured increments separately.
    sign=meta[:,None,-1]
    coherent=meta[:,None,-2]
    offset=context[...,22].abs()
    steady=(1./(1.+(offset/1.4).pow(3)))
    # Evidence that the local stress is outside the support of historical
    # trials is unfavorable to the transported response.
    mismatch=(scatter[...,0,:9].median(-1).values-.14).relu()
    q=1./(1.+2.*mismatch)
    T=((sign-.38)/.41).clamp(0.,1.)
    R=((coherent-sign-.23)/.48).clamp(0.,1.)
    expected=(hist[...,4,:3].mean(-1)-hist[...,0,:3].mean(-1))
    strong=(.5+expected*12.).clamp(0.,1.)
    trust=(T*q*steady*(.45+.55*strong)).clamp(0.,1.)
    real=(R*q*steady).clamp(0.,1.)
    # Discard unreliable readouts with inconsistent output amplitude
    # and severe nonstationarity of observations between the two periods.
    change=(offset-1.).relu()
    screen=.10*scatter.clamp(.0,3.)+.27*(energy-1.).relu().clamp(.0,3.)
    stable=logit-12.*(screen+.15*change[...,None,None]*(~common))
    mix=(qnorm*logit.softmax(-1)[...,None]).sum(-2)
    screened=(qnorm*stable.softmax(-1)[...,None]).sum(-2)
    premix=(qnorm*(stable.masked_fill(~common,-torch.inf)).softmax(-1)[...,None]).sum(-2)
    level=(qnorm*(stable*.47).softmax(-1)[...,None]).sum(-2)
    # A measured rather than a nominal gain. Estimate using shrinkage
    # to the unit mapping from the retained exterior blocks.
    measured=(qnorm*stable.softmax(-1)[...,None]*gain.clamp(.0,1.2)[...,None]).sum(-2)
    def pick(m,s,t):
        a=s[...,None]
        b=(1.-a)*t[...,None]
        zero=m[...,4,:]
        regular=b*(m[...,1,:]-zero)
        baseline=zero+regular
        use=lambda j:baseline+a*(m[...,j,:]-zero)
        return use(0),baseline,use(2),use(3),zero
    # Never estimate an individual propagation weight from another query.
    support=steady*q
    alpha=(1.-support).clamp(0.,1.)[...,None,None]
    z=mix+(screened-mix)*alpha
    selected,unsigned,reversed0,pair,plain=pick(z,trust,real)
    relax=pick(level,trust,real)[0]
    tight=pick(measured,trust,real)[0]
    signed=pick(screened,trust,real)[0]
    blind=pick(z,torch.ones_like(trust),real)[0]
    nohist=pick(z,T,real)[0]
    nodir=pick(z,strong*q*steady,real)[0]
    # Revert to zero contrast when the recordings imply only unresolved
    # motion. This still incurs the entire target error.
    corr=(context[...,5]+1.)*.5
    diffuse=(match[...,4,:].amin(-1).exp()-.05)
    shrink=(1.-.75*((diffuse-.94)/.09).clamp(0.,1.))
    light=1.-.7*(1.-support)
    limit=selected*light[...,None]
    power=pick(z,trust.square(),real.square())[0]
    mild=pick(z,trust.sqrt(),real.sqrt())[0]
    sparse=shrink[...,None]*selected
    cautious=shrink[...,None]*signed
    fields=torch.stack((selected,unsigned,reversed0,pair,plain,blind,nohist,nodir,
            premix[...,0,:],signed,relax,limit,power,mild,sparse,cautious),-2)
    stats=torch.stack((sign.expand_as(trust),coherent.expand_as(trust),offset,trust,real,
                       diffuse,q,shrink,rms(selected),rms(selected-plain),rms(tight-selected)),-1)
    return fields*scale[...,None,None]+DC[...,None,None],stats


def read(h,q,g):
    return value(*d.pack(h,q,g))
