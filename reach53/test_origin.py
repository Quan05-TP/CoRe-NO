import unittest
import torch
from . import origin as m, origin_data as d
from .test_disjoint import measurements


class Tests(unittest.TestCase):
    def test_variational(self):
        torch.manual_seed(824)
        u = m.clip_ball(torch.randn(32, m.K, 16, dtype=torch.double))
        p = torch.randn(32, m.K+1, dtype=torch.double).softmax(-1)
        r = torch.tensor(m.RADII, dtype=torch.double)
        x = u[:, 0]*0.
        base = m.radial_cost(x, p, u, r)
        flat = m.rms((p[:, 1:, None]*u).sum(1)) <= p[:, :1]
        for n in (1, 2, 3, 5):
            v = m.solve(p, u, r, n)
            self.assertTrue(torch.equal(m.square(v)==0., flat))
            y = m.radial_cost(v, p, u, r)
            self.assertTrue((y <= base + 1.e-10).all())
            base = y
        const = torch.ones(32, 16)
        b, z = m.target(const, const[:, :1], r.float())
        self.assertTrue((b[:, 0] == 1.).all() and (z == 0.).all())
        a = torch.randn_like(const)
        b, z = m.target(a, const[:, :1], r.float())
        torch.testing.assert_close(b.sum(1), const[:, 0])
        torch.testing.assert_close((b[:, 1:]@r.float())[:, None]*z, m.centered(a))

    def test_signed(self):
        p, y = measurements()
        q = p.clone()
        q[:, :75] *= -1
        const = p.clone()
        const[:, :75] = .125
        for name in m.ARMS:
            net = m.Origin(name)
            torch.testing.assert_close(net(p), -net(q), atol=2.e-6, rtol=1.e-5)
            torch.testing.assert_close(net(const), 0.*y)
            loss = m.objective(net, torch.cat((p, y), 1))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all()
                                for t in net.parameters()))

    def test_data(self):
        for panel, n in zip(d.PANELS, d.COUNTS):
            if panel == "Rolls":
                self.assertEqual(n, len(d.SAMPLES))
                continue
            rows = [i for f in d.inventory() if panel==f.panel for i, _, _ in d.work(f)]
            self.assertEqual(sorted(rows), list(range(n)))
