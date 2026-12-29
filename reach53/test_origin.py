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


class DecisionTests(unittest.TestCase):
    def test_paths(self):
        from . import origin_policy as policy, origin_study as study
        from .frontier_policy import OFFSET, L, N
        self.assertEqual(len(study.DESIGN.readers), 66)
        self.assertEqual(len(set(study.DESIGN.readers)), 66)
        self.assertEqual(len(set(policy.POLICY)), 32)
        p, _ = measurements()
        q = torch.cat((p[:, :27], p[:, 75:76]//6, p[:, 76:77]), 1)
        z = torch.rand(len(q), OFFSET+L+N)
        z[:, :29] = q
        z[:, 29] = torch.arange(len(q))%4
        mirror = q.clone()
        mirror[:, :27] *= -1
        group = {}
        for name in policy.POLICY:
            net = policy.build(name)
            group[name] = net
            value, risk = net.scores(q)
            self.assertEqual(value.shape, (len(q), N))
            if name in policy.NEW:
                torch.testing.assert_close(net.scores(mirror)[0], value)
            loss = policy.objective(net, z)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all()
                                for t in net.parameters()))
        acts, risk = policy.decide(group, q, torch.arange(3))
        self.assertEqual(risk.shape, (len(q), len(policy.POLICY), N))
        self.assertTrue(((acts >= 0) & (acts < N)).all())

    def test_counterfactual(self):
        from .origin_policy import supervision
        err = torch.rand(54, 6)
        floor, better, worse = supervision(err, False).unbind(1)
        torch.testing.assert_close(floor[:, :1] - floor, better-worse)
        self.assertTrue((floor.amin(-1) == 0.).all())
        torch.testing.assert_close(supervision(err, False), supervision(err+5., False))
