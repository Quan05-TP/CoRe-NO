"""Synthetic accounting and two-component convex optimization."""
import unittest
import torch
from . import gradient_audit as audit
from .gradient import Gradient
from .test_disjoint import measurements


class Accounting(unittest.TestCase):
    @torch.no_grad()
    def test_decomposition(self):
        x, y = measurements()
        reader = Gradient("Gradient").eval()
        for p in (x, torch.cat((0.*x[:, :75], x[:, 75:]), 1)):
            r = audit.extract(reader, p)
            pred = reader(p)
            v = audit.describe(y.double(), r.double(), pred.double())
            d = dict(zip(audit.KEYS+audit.RATES+("signal",), v.T))
            self.assertTrue(torch.isfinite(v).all())
            torch.testing.assert_close(d["actual"]+d["zero_gain"], d["signal"])
            torch.testing.assert_close(d["weighted_plane_gain"]+
                                       d["weighted_fallback_gain"]+d["convexity"], d["zero_gain"])
            torch.testing.assert_close(d["on_gain"]+d["off_gain"], d["improved"])
            self.assertTrue((d["hull"] <= d["best_vertex"]+1.e-9).all())
            self.assertTrue((d["hull_gap"] >= -1.e-6).all())

    def test_hull(self):
        a = torch.tensor([[1., 0.]]).double()
        b = a.flip(1)
        for target, expected in [(.4*a+.5*b, 0.), (a+b, .5), (-a-b, 1.), (a-b, 2.**-.5)]:
            self.assertAlmostEqual(float(audit.hull(target,a,b)),expected)
        for point in (a, .8*a, .3*a, -.7*a, a*0.):
            self.assertLess(float(audit.hull(point, a, -a)), 1.e-12)
        self.assertAlmostEqual(float(audit.hull(a, b, b)), 2.**-.5)
