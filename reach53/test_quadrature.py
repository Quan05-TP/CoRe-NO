import unittest
import torch
from .quadrature import invert,phase,turn
from .geometry import CORE,PRIMARY


def problem(l,n=32,slow=.34,fast=1.42):
    p=torch.tensor(l.xy()+.5,dtype=torch.float64)
    t=torch.as_tensor(l.times(),dtype=p.dtype)
    c=torch.tensor(CORE,dtype=p.dtype)+.5
    k=torch.stack([torch.linspace(.06,.55,n,dtype=p.dtype),torch.linspace(-.32,.05,n,dtype=p.dtype)],1)
    theta=torch.linspace(.24,5.,n,dtype=p.dtype)
    rate=torch.linspace(slow,fast,n,dtype=p.dtype)
    def wave(x,q):
        return torch.cos((k@x.T)[:,None,:]+theta[:,None,None]-rate[:,None,None]*q[None,:,None])
    obs=wave(p,t)+3.25
    target=wave(c,torch.arange(-1,3,dtype=p.dtype)).diff(dim=1)
    step=torch.full_like(rate,l.step)
    return obs,torch.ones_like(obs[:,0]),p[None].expand(n,-1,-1),step,c,target,rate,k


class TestQuadrature(unittest.TestCase):
    def test_identified(self):
        for l in PRIMARY:
            x,mask,xy,step,c,y,w,k=problem(l)
            v,m=invert(x,mask,xy,step,c,1.e-5)
            torch.testing.assert_close(m["phase"],w*step)
            torch.testing.assert_close(m["offset"],torch.full_like(w,3.25))
            torch.testing.assert_close(m["rate"],k)
            torch.testing.assert_close(v[:,0],y)
            if l.step==1:torch.testing.assert_close(v[:,1],y)
            else:self.assertGreater(float((v[:,1]-y).square().mean()),.5)

    def test_temporal_alias(self):
        for l in PRIMARY[1::2]:
            x,m,p,s,c,y,w,k=problem(l,slow=1.76,fast=2.8)
            v,q=invert(x,m,p,s,c,1.e-5)
            torch.testing.assert_close(v[:,1],y)
            torch.testing.assert_close(q["rate"],-k)
            torch.testing.assert_close(q["phase"],2*torch.pi-w*s)
            self.assertGreater(float((v[:,0]-y).square().mean()),.5)
            ti=torch.tensor(l.times(),dtype=x.dtype)
            prefix=q["aligned"][:,0,None]
            alias=(k@p[0].T)[:,None]+torch.linspace(.24,5.,len(w),dtype=x.dtype)[:,None,None]
            a=torch.cos(alias-(w-torch.pi)[:,None,None]*ti[None,:,None])
            torch.testing.assert_close(a+3.25,x)

    def test_unmeasured(self):
        x,m,p,s,c,y,w,k=problem(PRIMARY[10])
        m[:,[0,3,5,12,17,24]]=0.
        v,q=invert(x*m[:,None],m,p,s,c)
        z,_=invert(x*m[:,None]+(1.-m[:,None])*3.e6,m,p,s,c)
        torch.testing.assert_close(z,v)
        torch.testing.assert_close(z[:,0],y)
        u,_=invert(-x,m,p,s,c)
        torch.testing.assert_close(u,-v)
        null,_=invert(torch.ones_like(x),m,p,s,c)
        torch.testing.assert_close(null,torch.zeros_like(null))
