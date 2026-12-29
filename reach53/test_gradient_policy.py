import unittest
import torch
from .test_disjoint import measurements


class DecisionTests(unittest.TestCase):
    def test_paths(self):
        from . import gradient_policy as policy, gradient_study as study
        from .frontier_policy import OFFSET, L, N
        self.assertEqual(len(study.DESIGN.readers), 74)
        self.assertEqual(len(set(study.DESIGN.readers)), 74)
        self.assertEqual(len(set(policy.POLICY)), 36)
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

    def test_slacks(self):
        from . import gradient_policy as policy, gradient_study as study
        from .frontier_policy import OFFSET, L, N
        from .horizon_policy import public_unit
        q = torch.rand(35, OFFSET+L+N)
        y = torch.randn(35, 1, 16)
        pred = torch.randn(35, N, 16)
        i, j = torch.triu_indices(N, N, 1)
        e = (y-pred).square().mean(-1).sqrt()
        d = (pred[:, i]-pred[:, j]).square().mean(-1).sqrt()
        q[:, -N:] = e
        q[:, OFFSET:OFFSET+L] = d/(public_unit(q)[:, None]+.01)
        a, b = policy.targets(q).unbind(1)
        self.assertTrue((a>=0.).all() and (b>=0.).all())
        torch.testing.assert_close(a+b, d)
        torch.testing.assert_close(a-b, e[:, j]-e[:, i])
        net = policy.build(policy.NEW[0])
        torch.testing.assert_close((a-b) @ net.edges / N, e.mean(1, True)-e)
        self.assertEqual(sum(study.COUNTS),692)
        self.assertEqual(sum(study.WINDOWS),14316)
        self.assertEqual(len(study.PANELS)*(16*len(study.TRAINED)+14),6818)
        for v in study.CONTRAST.values():
            self.assertAlmostEqual(sum(v),1.)
