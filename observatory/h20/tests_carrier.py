import unittest
import numpy as np
import torch
from . import carrier as C,packets as P,stream as S,joint as J,crossfit as R

class TestCarrier(unittest.TestCase):
    def test_field(self):
        torch.manual_seed(891)
        x=torch.randn(24,S.D)
        q=torch.from_numpy(P.masks()[:len(x)])
        t=torch.randn(12,500)
        labels=("Full-pace-coherent","First-pace-phase","Point-pace-direct","Full-equal-direct",
                "Full-pace-rigid","Phase-pace-static","Scale-pace-noscale")
        for name in labels:
            m=C.make(name)
            a,f,s=m.pack(x[:,:S.N],q,12)
            y,b=m.predict(x[:,:S.N],q)
            torch.testing.assert_close(a,y[:,0,m.center],rtol=1.e-5,atol=2.e-6)
            if m.method not in ("First","Point"):
                torch.testing.assert_close(f,y[-12:],rtol=1.e-5,atol=2.e-6)
            torch.testing.assert_close(s,b[-12:])
            loss=C.fast_risk(m,x,q,12,t)
            slow=J.risk(m,x,q,12,t)
            torch.testing.assert_close(loss,slow)
            p=torch.autograd.grad(loss,tuple(m.parameters()),allow_unused=True)
            v=torch.autograd.grad(slow,tuple(m.parameters()),allow_unused=True)
            for d,e in zip(p,v):
                if e is None:self.assertTrue(d is None)
                elif d is None:self.assertEqual(float(e.abs().max()),0.)
                else:torch.testing.assert_close(d,e,rtol=1.e-4,atol=3.e-6)

    def test_generators(self):
        model=C.make("Full-pace-coherent")
        layer=model.map
        time,depth=model.times,model.depths
        with torch.no_grad():
            layer.delta.normal_()
            r,i=layer.generator(time,depth)
            self.assertTrue(((r*r+i*i)<=1.000001).all())
            table=layer.table(time,depth)
            self.assertEqual(table.shape,(192,500))
            layer.action="reset"
            self.assertGreater(float((layer.table(time,depth)-table).norm()),1.e-4)
            layer.action="flat"
            t=layer.table(time,depth).reshape(192,5,10,10)
            torch.testing.assert_close(t,t[:,:,:,:1].expand_as(t))

    def test_moment(self):
        rng=np.random.default_rng(2712)
        g=rng.uniform(-1,1,(2048,60))
        w=rng.dirichlet(np.ones(60)*.14,2048)
        g[:,0]=0.
        a,b=(g*w).sum(1),(g*g*w).sum(1)
        p=((g>0)*w).sum(1)
        lo,hi=R.bounds(a,b)
        self.assertTrue(np.all((lo<=p+1.e-9)&(p<=hi+1.e-9)))
        # Dual certificates when s >= |mu| and on one-sided two-point laws.
        mu=rng.uniform(-1,1,512)
        s=abs(mu)+(1.-abs(mu))*rng.random(512)
        np.testing.assert_allclose(R.bounds(mu,s)[0],.5*(s+mu),rtol=1.e-7)
        p,v=rng.uniform(.001,.99,(2,2048))
        np.testing.assert_allclose(R.bounds(p*v,p*v*v)[0],p,rtol=1.e-7)
