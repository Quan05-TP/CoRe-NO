"""Estimate the value of dynamical corrections before seeing a target.

A query supplies one 75-vector. In each spatial frequency band, columns of
a dictionary contain candidate responses for that case. Regress the
*joint* error metric of these directions on exterior diagnostics. Joint moments
retain the sign of the cross term between two displacement estimates.

All rows defining the decision are from independent source simulations.
No training group can also supply an example for learning the decision.
"""
import torch
from transport28 import ambiguity as A


def magnitude(z):
    return z.square().mean(-1,keepdim=True).clamp_min(1.e-40).sqrt()


def signals(x,meta,diag):
    # A small invariant feature vector. RMS contrasts and their ratios are
    # more reliable under a unit change than a threshold on the field level.
    d=meta[:,64:80]
    dt=d[:,7:8].clamp_min(1.e-9)
    rate=d[:,12:13].clamp_min(1.e-20)
    evidence=d[:,:4]
    right=evidence.amax(1,keepdim=True).clamp_min(0.)
    margins=evidence-right
    net,first,second,flow=meta[:,:64].split(16,1)
    similarity=lambda a,b:((a*b).mean(-1,keepdim=True)/(magnitude(a)*magnitude(b)))
    ratios=torch.cat([magnitude(a)/rate for a in (net,first,flow)],1)
    delta=magnitude(first-second)/rate
    a=x.double()
    # The first 16 channels are the same eight repeated locations.
    f=a[:,:8]-a[:,8:16]
    shape=magnitude(f-f.mean(1,keepdim=True))/magnitude(f)
    d0=d[:,13:14]
    ext=diag[:,6:10]
    motion=diag[:,10:13]
    return torch.cat(((dt.log()+.6)*1.6,(right/11.).asinh(),
                      (margins/7.).asinh(),(evidence/12.).asinh()*.45,
                      (d0/27.).asinh(),ratios.asinh()*.6,shape*.63,
                      delta.asinh()*.35,similarity(net,first)*.49,
                      similarity(net,flow)*.31,diag[:,:3]*.84,
                      ext.clamp(-.4,.4)*1.7,motion*.57),1).clamp(-12.,12.)


def dictionary(notes,base,rule,diag):
    # The zero vector is always feasible, with any unused mass assigned to
    # it. Make the scale limit relative to measured temporal variation.
    rate=notes[:,76:77]
    net,first,second,flow=notes[:,:64].split(16,1)
    bridge=diag[:,16:32]
    inp=(base.double(),A.bounded(net,rate*2.),flow,bridge)
    return torch.stack(inp,1)@rule.basis.T


def moments(notes,base,y,rule,diag):
    # Use a common relative weight across scales to target mean RMSE.
    u=dictionary(notes,base,rule,diag)
    t=y.double()@rule.basis.T
    g=rule.owner
    rate=notes[:,76:77].clamp_min(1.e-20)
    s=rate*(magnitude(t)+.18*rate)
    gram=(u.unsqueeze(2)*u.unsqueeze(1)).flatten(1,2)@g
    rhs=(u*t[:,None])@g
    return torch.cat((gram,rhs),1)/s[:,:,None]


def library(x,y,notes,base,rule,diag):
    f=signals(x,notes,diag)
    m=moments(notes,base,y,rule,diag)
    n=len(f)
    assert n==len(m) and n>=256
    assert torch.isfinite(m).all()
    return f,m.flatten(1)


def estimate(feat,lib,temperature):
    # Kernel smoothing on fixed reference histories, never query-query.
    keys,values=lib
    d2=feat.square().sum(1,keepdim=True)+keys.square().sum(1)[None]-2.*feat@keys.T
    score=-.5*d2/temperature**2
    w=torch.softmax(score,1)
    m=(w@values).reshape(len(feat),20,4).transpose(1,2)
    return m[:,:,:16].reshape(-1,4,4,4),m[:,:,16:],d2.min(1).values,w.square().sum(1)

def optimize(gram,rhs,penalty,anchor,whole=False):
    # Convex constrained problem, with an explicit zero response as the
    # fifth alternative. Solve all bands in parallel with a ridge term.
    if whole:
        gram=gram.sum(1,keepdim=True).expand_as(gram)
        rhs=rhs.sum(1,keepdim=True).expand_as(rhs)
    k=gram.shape[-1]
    f=gram.flatten(0,1)
    b=rhs.flatten(0,1)
    lam=penalty*(f.diagonal(dim1=1,dim2=2).mean(1,keepdim=True)+.012)
    old=torch.zeros_like(b)
    old[:,0]=anchor
    h=f+torch.diag_embed(lam.expand_as(b))
    g=b+lam*old
    # Projected gradient with a spectral upper bound, fixed iteration
    # count and a simplex projection. Results never depend on batch size.
    l=h.abs().sum(2).amax(1,keepdim=True)
    q=old
    prev=q
    div=torch.arange(1,k+1,dtype=b.dtype,device=b.device)
    for i in range(24):
        w=q+(q-prev)*(i/(i+3.))
        v=w+(g-(h*w[:,None]).sum(2))/l
        vals=torch.sort(v,1,descending=True).values
        t=((vals.cumsum(1)-1.)/div).amax(1,keepdim=True).clamp_min(0.)
        prev,q=q,(v-t).clamp_min(0.)
    return q.view(-1,4,k)


def decide(x,base,notes,law,rule,diag,style="Value"):
    feat=signals(x,notes,diag)
    directions=dictionary(notes,base,rule,diag).transpose(1,2)
    parts=[]
    coeff=[]
    for temp,ridge in ((.72,.044),(1.13,.12)):
        gram,b,d2,concentration=estimate(feat,law,temp)
        w=optimize(gram,b,ridge,.8,style=="SingleScale")
        outlier=torch.sigmoid((d2[:,None]-5.)/1.15)
        narrow=torch.sigmoid((concentration[:,None]-.125)/.041)
        rho=1.-(1.-outlier)*(1.-narrow)
        if style=="NoShift":rho=rho*0.
        zero=w.new_tensor([1.,0.,0.,0.])
        w=w+rho[:,:,None]*(zero-w)
        a=(rule.owner@w*directions).sum(2)
        parts.append(a@rule.basis)
        coeff.append(w)
    first,second=parts
    if style=="Point":second=first
    final,ratio=A.action(first,second,rule.basis,rule.owner)
    out=notes.clone()
    out[:,16:32]=first
    out[:,32:48]=second
    out[:,79]=ratio.mean(1)
    return final,out,torch.stack(coeff,1)
