"""Fast CPU wiring and differential checks run in the cluster environment."""
import torch
import math
import tempfile
from pathlib import Path
from spectral import real,Resolver
from closure import Precision
from ambiguity513 import directions,propagated,contrast
from structure514 import Structure,objectives,input_keys,decomposition,ARMS
from assessment514 import summary
from banks513 import CHANNELS

def check():
    torch.manual_seed(521)
    torch.set_num_threads(1)
    x=torch.rand(2,1,256,256)
    assert torch.allclose(decomposition(x).sum(1,keepdim=True),x,atol=.000001)
    y=torch.rand(2,256,256)
    for name in ARMS:
        size=sum(CHANNELS[k] for k in input_keys(name))
        z=torch.randn(2,size,256,256)*.13
        model=Structure(name,width=8,depth=1)
        out=model(z)
        loss,rel,risk=objectives(out,y)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        metrics=summary(out,y,z[:,2],True)
        assert all(m.shape==(2,) and torch.isfinite(m).all()for m in metrics.values())
        print('test',name,len(metrics),float(rel))
    verify_profile()
    print('verified')

def verify_profile():
    from reliability import transform
    torch.manual_seed(4815)
    src=torch.randn(200,32,4,dtype=torch.complex64)
    y=src[:3]
    m=Precision(src,4,.2)
    z=torch.zeros(3,32)
    for mode in ('piece','slow','free'):
        L,B=m.one(y,z,z,mode,(1.,1.),'gn',geometry=True)
        assert torch.isfinite(L).all()
        M,Ld=directions(m,y,z,z,mode,64)
        calc=M.transpose(1,2)@M
        gold=B@torch.linalg.inv(L)@B.T
        assert torch.allclose(calc,gold,atol=2.e-5,rtol=.001)
        # Compare the change in whitened features with a finite difference.
        theta=torch.randn(len(B.T))
        v=(B@theta).reshape(32,2)
        a,b=v.unbind(1)
        h=.004
        f=lambda step:m.corr(transform(y,-step*a,-step*b))
        dx=(f(h)-f(-h))/(2*h)
        target=(dx*(dx@m.Q)).sum(1)+theta.square().sum()
        actual=theta@(L@theta[:,None])
        d=((actual.flatten()-target).abs()/target.abs()).max()
        assert d<.001,d
        print('GN',mode,float(d))

if __name__=='__main__':check()
