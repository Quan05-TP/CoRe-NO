import unittest
import torch
from . import census_spatial as cs
from .disjoint_fit import loss
from .test_disjoint import measurements


class SpatialTest(unittest.TestCase):
    def test_spatial_inputs(self):
        p, y = measurements()
        for name in cs.NAMES:
            net = cs.Spatial(name)
            x, m, code, step, units = net.tokens(p)
            self.assertEqual(x.shape, (len(p), 33, 9))
            self.assertTrue((m[:, :, :5].sum((1, 2)) == 75).all())
            self.assertTrue((m[:, :, 8].sum(1) >= 25).all())
            self.assertEqual(len(code.unique()), 18)
            self.assertTrue(torch.isfinite(step).all() and (units > 0.).all())
            out = net(p)
            self.assertEqual(out.shape, y.shape)
            self.assertTrue(torch.isfinite(out).all())
            a = p.clone()
            a[:, :75] *= -1
            if name == "OddGraph":
                torch.testing.assert_close(net(a), -out, rtol=2.e-5, atol=2.e-6)
            a[:, :75] = p[:, :75]*2.
            torch.testing.assert_close(net(a), 2.*out, rtol=2.e-5, atol=2.e-6)
            a[:, :75] = 0.
            self.assertTrue((net(a).abs() < 1.e-10).all())
            value = loss(net, torch.cat([p, y], 1))
            value.backward()
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all()
                                for q in net.parameters()))
