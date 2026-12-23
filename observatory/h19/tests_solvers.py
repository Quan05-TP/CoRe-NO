import unittest
import math,torch
import numpy as np
from . import plumes,wave,stock

class PhysicsTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_momentum(self):
        a=plumes.Slab(24,2*math.pi,.05,"cpu")
        a.start(4,67417)
        def residual(x):
            for k in ("div","wall","count"):
                self.assertLess(x[k],1.e-5)
        residual(a.residuals())
        torch.testing.assert_close(a.project(a.state),a.state,rtol=1.e-4,atol=.0001)
        torch.testing.assert_close(plumes.fft(plumes.real(a.state)),a.state,atol=.0001,rtol=.0002)
        for _ in range(20):a.step()
        residual(a.residuals())
        q=a.state*0
        torch.testing.assert_close(a.update(q),q)
        self.assertEqual(a.view().shape,(32,20,20))

    def test_constant(self):
        for kind in wave.BASE:
            a,b,p=wave.start(64,8,237,kind,"cpu")
            w=wave.substeps(64,1.)
            ratio=b*(64/(20.*w))
            self.assertLessEqual(float(ratio.max()),.53)
            x=torch.ones_like(a)
            self.assertTrue(torch.equal(wave.reference(x,x,ratio),x))
            self.assertTrue(torch.equal(wave.reference(x,x,ratio,True),x))
            self.assertTrue(torch.isfinite(a).all())
            self.assertEqual(p.shape,(8,3))
            self.assertTrue(torch.allclose(wave.laplace(a),wave.laplace(a.mT).mT,atol=1.e-6))

    def test_analytic(self):
        # Known discrete acceleration of a sinusoidal plane wave away from walls.
        n=128
        x=torch.arange(n,dtype=torch.float64)
        a=.22
        v=torch.cos(a*x)[:,None].expand(n,n)[None]
        y=wave.laplace(v)
        val=(32*math.cos(a)-2*math.cos(2*a)-30)/12.
        torch.testing.assert_close(y[:,1:-1],v[:,2:-2,1:-1]*val,atol=1.e-11,rtol=1.e-10)
    def test_counts(self):
        self.assertEqual(len(stock.ALL),12)
        self.assertEqual(sum(steps*batch*8 for steps,batch,seed in stock.PAIRED.values()),1179648)
        for regime in ("wave","flow","both","original"):
            self.assertEqual(360%(2*len(stock.sources(regime))),0)
if __name__=="__main__":unittest.main()
