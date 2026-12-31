"""Response transfer tests on complete H116 sensor features."""
import torch
from . import batch141 as b,choose145 as train,relay145 as model
from .design80 import ctr,rms

ABLATE=("NoSign145","NoPath145","NoTime145")
PROBE=("Flip145","Reverse145","Scramble145","Still145","ZeroPath145","Reference145","NoBias145")
PRIMARY=model.ARMS[0]
READERS=b.TEACH+model.ARMS
SHARE=tuple(b.old.m8.d.ARMS)
assert tuple(model.ARMS)==(PRIMARY,*ABLATE)


@torch.no_grad()
def interventions(f,x):
    pred,static,change,ref,_,_=f(x,report=True)
    rev=torch.arange(20,device=x.device).unflatten(0,(4,5)).flip(1).flatten()
    scramble=rev.unflatten(0,(4,5))[:,[3,1,4,0,2]].flatten()
    original=f.permutation.clone()
    sign=f.flip.clone()
    order=f.order.clone()
    try:
        f.flip.fill_(-1.)
        alt=f(x)
        f.flip.copy_(sign)
        f.permutation.copy_(rev)
        back=f(x)
        f.permutation.copy_(scramble)
        random=f(x)
        f.permutation.copy_(original)
        f.order.zero_()
        constant=f(x)
    finally:
        f.flip.copy_(sign)
        f.permutation.copy_(original)
        f.order.copy_(order)
    # Remove only the unconstrained offset within the signed transfer.
    def no_bias(net,inputs,output):
        w=output.clone()
        w[:,model.K:model.K+model.M]=0.
        return w
    hook=f.mix.register_forward_hook(no_bias)
    try:nb=f(x)
    finally:hook.remove()
    z=torch.stack([pred,alt,back,random,constant,static,ref,nb],1)
    assert z.size(1)==1+len(PROBE)and z.isfinite().all()
    torch.testing.assert_close(pred,ctr(static+change),atol=2.e-5,rtol=2.e-5)
    return z


@torch.no_grad()
def predict(models,raw,scale):
    assert set(models)==set(model.ARMS)
    out=[]
    for x in raw.flatten(0,1).split(128):
        group=interventions(models[PRIMARY],x)
        vals=torch.stack([models[k](x)for k in ABLATE],1)
        out.append(torch.cat((group[:,:1],vals,group[:,1:]),1))
    v=ctr(torch.cat(out).unflatten(0,tuple(scale.shape)).double()*scale[...,None,None])
    assert v.isfinite().all() and v.shape==(*scale.shape,len(model.ARMS)+len(PROBE),16)
    return v


@torch.no_grad()
def combine(models,bank,raw,scale):
    v=predict(models,raw,scale)
    prev=b.readout(bank,raw,scale)
    k=len(b.TEACH)
    out=torch.cat((prev[:,:,:k],v,prev[:,:,k:]),2)
    names=READERS+PROBE+b.ALTS
    assert out.size(2)==len(names)==len(set(names))
    return names,out


def selected(home,i,clk,key,device="cuda"):
    return train.models(home,i,clk,key,device),b.train_bank(home,i,device,clk)


@torch.no_grad()
def integrity(x,reg):
    # Must pass even if a non-current query and a different history change.
    flat=x.flatten(0,1)
    t=flat[:min(12,len(flat))]
    q=t.clone()
    q[1:]=q[1:].roll(3,0)*-1.
    u=reg(t)
    v=reg(q)
    w=reg(t[:1])
    torch.testing.assert_close(u[0],v[0],atol=5.e-5,rtol=5.e-5)
    torch.testing.assert_close(u[0],w[0],atol=5.e-5,rtol=5.e-5)
    a,c,e,d,*_=reg(t,report=True)
    flip=interventions(reg,t)
    zz=reg(t)
    torch.testing.assert_close(a,u)
    torch.testing.assert_close(zz,u)
    assert float(rms(ctr(a)-a).max())<.00002
    return dict(other=float((u[0]-v[0]).abs().max()),size=float((u[0]-w[0]).abs().max()),
           sign=float(rms(flip[:,1]-u).mean()),reverse=float(rms(flip[:,2]-u).mean()),
           step=float(rms(e).mean()),state=float(rms(d).mean()))
