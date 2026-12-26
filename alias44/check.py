"""Synthetic checks of the H44 observation protocol, using no held files."""
import numpy as np
import torch
from . import protocol as P,design as D,ambiguity as M,operator_bank as B
from . import records as R,create,forward as F
from design43 import screen as S


@torch.no_grad()
def identity(net,x):
    # Single-law update must give the exact residual trace known
    # from direct conditioning on the full program.
    for i,(theta,terms)in enumerate(zip(net.prefix,net.terms)):
        q,_,_,_,m,_,_=theta
        _,cov,ids,eye=terms
        side=int(cov.shape[-1]**.5)
        energy=m[:,7:8]
        var=M.expected(cov.reshape(len(m),side,side),ids,eye,torch.ones_like(energy))**2
        arms=net.arms if i==0 else net.arms[2*i-2:2*i]
        direct=torch.stack([a[4][:,6]for a in arms],1)
        assert (direct<=energy+1.e-8).all()
        torch.testing.assert_close(var,direct,rtol=1.e-4,atol=1.e-6)
    a,b,p,s=M.moments(x[:,:67],net.prefix[0],net.terms[0])
    assert (b.diagonal(dim1=-2,dim2=-1)>=-1.e-15).all()
    assert (p>=0.).all()and(p<=1.0000001).all()and(s>=0).all()
    print("8 conditional design identities checked",flush=True)


@torch.no_grad()
def observations(net,x):
    net.eval()
    mode="Learned"
    y,j,q=S.predict(net,x,mode)
    ids=net.sensor.plan[j]
    sparse=torch.full_like(x[:,67:],float('nan')).scatter_(1,ids,x[:,67:].gather(1,ids))
    a=torch.cat([x[:,:67],sparse],1)
    p=S.predict(net,a)
    z=S.predict(net,a.flip(0))
    w=S.predict(net,-2.*a)
    for t,u,v,r,f in zip((y,j,q),p,z,w,(-2,1,1)):
        torch.testing.assert_close(t,u)
        torch.testing.assert_close(t,v.flip(0),atol=.00002,rtol=.00005)
        torch.testing.assert_close(f*t,r,atol=.00002,rtol=.00005)
    change=a.clone()
    change[:,67:].scatter_(1,ids[:,4:],x[:,67:].gather(1,ids[:,4:])*3.+1.)
    assert torch.equal(j,S.predict(net,change)[1])
    p=S.predict(net,a,forced=j)
    for t,u in zip((y,j,q),p):torch.testing.assert_close(t,u)
    print("mask, held action, unit sign, row order and exact replay checked",flush=True)


def run(device="cpu",old=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(44987)
    a=torch.randn(48,371,device=device)
    x=F.expand(a[:,:83])
    x[:2,F.columns()]=.5
    for k in (P.MODELS if old else P.EXTRA):
        net=create.create(k,a).to(device)
        if k in P.EXTRA:
            loss=net.loss(a,None)
            loss.backward()
            assert torch.isfinite(loss)
            assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in net.parameters())
        if k==P.PRIMARY:
            identity(net,x)
            observations(net,x)
        data,times=F.predict(net,x,16,chunk=32)
        assert R.validate(data,k,len(a))
        print(k,len(times),round(sum(times.values()),4),flush=True)
        del net
    print("checked",R.pin(P.manifest()),flush=True)


if __name__=="__main__":run()
