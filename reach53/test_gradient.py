import unittest
import numpy as np
import torch
from .gradient import ARMS, banks, Gradient, instruments, trust, objective
from .aperture import CORE, design, GAPS
from .test_disjoint import measurements


class Tests(unittest.TestCase):
    def test_reproduction(self):
        p, _ = measurements()
        for n in range(18):
            x, y, t = design(GAPS[n//6])[n%6].T
            p[n, :75] = torch.tensor(2. + .4*y - .2*x + t*(.9+.11*x-.062*y))
        v, *q = instruments(p[:18], banks())
        aim = torch.tensor([.11*(i+.5)-.062*(j+.5) for i,j in CORE])
        torch.testing.assert_close(v, aim.expand_as(v), atol=2.e-5, rtol=2.e-5)
        a, b = trust(q, "Gradient")
        self.assertLess(float(b.abs().max()), 1.e-4)
        self.assertGreater(float(a.min()), .9999)

    def test_arms(self):
        p, y = measurements()
        for name in ARMS:
            m = Gradient(name)
            with torch.no_grad():
                z = m(p)
                q = p.clone()
                q[:, :75] *= -2.
                torch.testing.assert_close(m(q), -2.*z, rtol=2.e-5, atol=2.e-5)
                q[:, :75] += 2.
                torch.testing.assert_close(m(q), -2.*z, rtol=2.e-4, atol=2.e-4)
                q[:, :75] = 1.
                self.assertLess(float(m(q).abs().max()), 1.e-8)
            loss = objective(m, torch.cat((p,y), 1))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for v in m.parameters():
                if v.grad is not None:
                    self.assertTrue(torch.isfinite(v.grad).all())
