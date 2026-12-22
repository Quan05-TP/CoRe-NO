"""Source generation, archive and estimator regression tests."""
import unittest
from pathlib import Path
import numpy as np
import torch
from . import waves,rolls,layout,laws,plans,mixture
torch.set_num_threads(1)

class Checks(unittest.TestCase):
    def test_archive(self):
        self.assertEqual(len(set(map(tuple,plans.INDEX[:,:16]))),1)
        for p in plans.PLANS:
            self.assertEqual(len(set(map(tuple,p))),75)
            self.assertTrue((p[:,2]<=0).all())
            self.assertFalse(((p[:,:2]>=5)&(p[:,:2]<15)).all(1).any())
        a=torch.arange(43*400).view(1,43,20,20)
        x=layout.compress(a,None)
        self.assertTrue((x["y"]==400).all())
        for i,p in enumerate(plans.PLANS):
            self.assertTrue(np.array_equal(plans.select(x["x"].numpy(),i)[0],
                a[0,p[:,2]+40,p[:,0],p[:,1]].numpy()))

    def test_odd(self):
        b=rolls.Box(4,32,4515034,"cpu",dt=1./48)
        q=b.state
        q[...,0]=1j
        for k in range(100):q=b.step(q)
        self.assertEqual(float(q[...,0].abs().max()),0.)
        a=torch.fft.irfft2(q)
        self.assertLess((a-rolls.odd(a)).abs().max().item(),1.e-5)
        u,w=(q[:,:1]*b.v).unbind(1)
        self.assertLess(torch.fft.irfft2(b.dx*u+b.dz*w).abs().max().item(),1.e-5)
        self.assertTrue((b.frame(q).mean((1,2))-1.5).abs().max().item()<.05)

    def test_waves(self):
        r=waves.rollout(12,60,11,'cpu')
        self.assertEqual(r["y"].shape,(12,16))
        self.assertGreater(float(r["y"].std()),1.e-4)

    def test_cov(self):
        o=laws.condition(laws.covariance(plans.PLANS[0]))
        self.assertGreater(np.linalg.eigvalsh(o["resid"]).min(),0.)
        self.assertLess(np.max(abs(o["gain"].sum(1))),1.e-8)
        u=laws.dct()
        torch.testing.assert_close(u.T@u,torch.eye(16))

    def test_fit(self):
        torch.manual_seed(28)
        x=torch.randn(640,75)
        y=.3*x[:,:16]+.03*torch.randn(640,16)
        o=mixture.fit(x,y,components=4,iterations=3)
        p=mixture.predict(x,o)
        self.assertGreater(float(torch.linalg.eigvalsh(o["resid"]).min()),0.)
        self.assertLess(float((p-y).std()),.06)
        torch.testing.assert_close(mixture.predict(x*2.1+3,o),p*2.1,atol=1.e-5,rtol=1.e-5)

if __name__=="__main__":unittest.main()
