"""Numerical invariance, source, and budget checks without target labels."""
import unittest
import numpy as np,torch,math
from observatory.h15 import reader,innovation,orbit,modalcheck,pack
from . import modes,clocked,checks,dedalus,cases,heated,decision

torch.set_num_threads(1)

class Geometry(unittest.TestCase):
    def test_exterior(self):
        x,z=np.meshgrid(np.arange(256)/64.,.5*(1-np.cos(math.pi*(np.arange(64)+.5)/64)),indexing="ij")
        coords=np.stack([x,z],-1)
        mask=((x>=1.)&(x<3.)&(z>=.25)&(z<.75))
        field=dedalus.project(mask.astype(float),coords)[0]
        expected=np.zeros_like(field)
        expected[5:15,5:15]=1
        np.testing.assert_allclose(field,expected,rtol=1.e-6)
        p=np.random.default_rng(3).normal(size=(3,25,20,20))
        p[:,:,5:15,5:15]=0.
        d=cases.columns(dict(x=p),list(range(24,-1,-1)))
        for name in cases.PLANS:
            self.assertEqual(d[name].shape,(3,75))
            plan=pack.layout(name)
            self.assertEqual(len(set(map(tuple,plan))),75)
            self.assertTrue(np.all(plan[:,2]<=0))
            self.assertTrue(np.all(plan[:,3]==0))

    def test_phase_composition(self):
        torch.manual_seed(331996)
        a,b=torch.randn(2,103,3,dtype=torch.float64)
        k=torch.randn(55,3,dtype=torch.float64)
        z=modes.wave(a,k)
        w=modes.wave(b,k)
        torch.testing.assert_close(modes.multiply(z,w),modes.wave(a+b,k))
        torch.testing.assert_close(modes.multiply(z,modes.conj(w)),modes.wave(a-b,k))
        for name in cases.PLANS:
            plan=reader.geometry(name)
            group=reader.group(name)
            net=clocked.Clock(plan,torch.eye(75),group)
            h=torch.randn(33,group,192)
            tau,damp=net.clock(h)
            a,b=torch.rand(2,1,1,1)
            def propagator(t):
                return torch.polar(torch.exp(-t*damp),t*tau)
            torch.testing.assert_close(propagator(a)*propagator(b),propagator(a+b))
            self.assertTrue((damp>0).all())

    def test_reference(self):
        self.assertLess(checks.heat_check()["absolute_error"],1.e-5)
        self.assertLess(checks.wave_check()["relative_error"],.02)

class Readers(unittest.TestCase):
    def test_loss(self):
        torch.manual_seed(545)
        y=torch.randn(55,16,dtype=torch.double)
        a=torch.randn_like(y)
        d=decision.exact_delta(a,y)
        for j in range(16):
            b=a.clone()
            b[:,j]=0
            torch.testing.assert_close(d[:,j],(y-b).norm(dim=1)-(y-a).norm(dim=1))
        # It is possible for a majority of cases to benefit and the mean
        # squared error still to increase.
        z=torch.tensor([[1.],[1.],[-4.]])
        val,w=decision.costs(z,torch.ones_like(z))
        self.assertGreater(float((val>0).float().mean()),.5)
        self.assertLess(float(val.mean()),0.)
        self.assertLess(float(w.mean()),0.)

    def test_hidden_station(self):
        for n in cases.PLANS:
            plan=reader.geometry(n)
            a=torch.randn(500,75)
            g=a.T@a/len(a)
            F=modes.innovations(plan,g)[0]
            same=np.equal(plan[None,:,:2],plan[:,None,:2]).all(-1)&~np.eye(75,dtype=bool)
            self.assertEqual(float(F[same].abs().max()),0.)
            self.assertEqual(float(F[plan[:,2,None]>plan[None,:,2]].abs().max()),0.)
            self.assertLess(float(F.sum(0).abs().max()),2.e-5)

    def test_independence(self):
        torch.manual_seed(8341)
        for name in cases.PLANS:
            g=torch.eye(75)
            q=torch.randn(10,75)
            for m in (modes.Evolution,clocked.Clock):
                model=m(reader.geometry(name),g,reader.group(name))
                p=model(q)
                torch.testing.assert_close(p[:1],model(q[:1]),atol=2.e-6,rtol=1.e-5)
                p.square().mean().backward()
                for param in model.parameters():
                    if param.requires_grad:self.assertTrue(bool(param.grad.isfinite().all()))
                v=modalcheck.features(model,q)
                self.assertEqual(v[2].shape,(10,16,16))
                self.assertTrue(torch.isfinite(model(torch.zeros_like(q))).all())

if __name__=="__main__":unittest.main()
