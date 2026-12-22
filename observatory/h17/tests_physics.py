"""CPU-only identities for held geometry generation, no private data."""
import unittest
import torch,numpy as np
from . import cavity as C,corridor as G
class Physics(unittest.TestCase):
    def test_mixed(self):
        for n in (80,160):
            p,r,k=G.geometry(n,36,53007,"cpu")
            self.assertTrue(torch.isfinite(p).all())
            self.assertGreaterEqual(float(r.min()),float(np.exp(-1.))-.0001)
            self.assertLessEqual(float(r.max()),float(np.exp(10.))+.01)
            self.assertEqual((k==2).sum().item(),12)
            self.assertEqual(k.shape,(36,))
            self.assertTrue((p.abs().amax((1,2))>0.).all())

    def test_conditions(self):
        for n in (48,64,72,80):
            m=C.Domain(n,3,device="cpu")
            for _ in range(10):m.state=m.step(m.state)
            a=m.state
            self.assertLess(m.wall_error(),1.e-5)
            b=m.enforce(a)
            torch.testing.assert_close(a,b,atol=.00012,rtol=.0001)
            error=torch.fft.irfft2(a[:,1])[:,:,::n//2]
            self.assertLess(float(error.abs().max()),1.e-6)
            dx=torch.fft.irfft2(a[:,1:2]*m.dx)[:,:,::n//2]
            self.assertLess(float(dx.abs().max()),1.e-5)
            # Divergence vanishes mode-by-mode. The conductive state
            # is stationary and its bin mean equals the exact integral.
            self.assertLess(float((m.dx*m.v[0]+m.dz*m.v[1]).abs().max()),1.e-6)
            u=torch.zeros_like(a)
            torch.testing.assert_close(m.step(u),u)
            v=m.frame(u)
            avg=1.-(torch.arange(20)+.5)/20
            torch.testing.assert_close(v,avg.expand_as(v),atol=2.e-6,rtol=1.e-5)
    def test_offset(self):
        frames={i:torch.randn(6,20,20)for i in (24,16,8,4,3,2,1,0,-1,-2)}
        z=C.summarize(frames)
        for v in frames.values():v[:,5:15,5:15]=0.
        y=C.summarize(frames)
        self.assertEqual(z["hidden"].shape,(6,5,10,10))
        for k in C.PLANS:torch.testing.assert_close(z[k],y[k])
        self.assertEqual(float(y["y"].abs().max()),0.)
        self.assertGreater(float(z["y"].abs().max()),0.)
if __name__=="__main__":unittest.main()
