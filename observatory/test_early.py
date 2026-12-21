import unittest
import numpy as np
import torch
from . import inputs, early, train


class TestSupplement(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.xy = np.argwhere(inputs.panel.MASK)
        self.x = torch.randn(4,5,20,20)

    def test_inventory(self):
        jobs = list(early.cases())
        self.assertEqual(len(jobs),336)
        self.assertEqual(len(set(jobs)),336)

    def test_shrink(self):
        v = early.Control("shrink",self.xy)(self.x)
        p = train.unpack(self.x)[1]
        d, a = v[:,1]-v[:,0], p[:,1]-p[:,0]
        self.assertTrue((d.abs() <= a.abs()+1.e-6).all())
        self.assertTrue((d*a >= -1.e-6).all())
        v.mean().backward()

    def test_trainable(self):
        m = early.Control("gate",self.xy)
        self.assertTrue(all(p.requires_grad == k.startswith("op.trust.")
                            for k,p in m.named_parameters()))
        m(self.x).sum().backward()
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in m.op.trust.parameters()))
        n = early.Control("no_warp", self.xy)
        self.assertTrue(all(not p.requires_grad and torch.count_nonzero(p) == 0
                            for p in n.op.adapt.parameters()))

    def test_prior(self):
        model = early.Control("full", self.xy)
        q = self.x[:1].repeat(64,1,1,1)
        pred = early.predict(model,None,{"A":(q,0.,1.)})
        np.testing.assert_array_equal(pred["A"],pred["A_prior"])
        self.assertGreater(abs(pred["A_last"]-pred["A"]).max(),0.)
