import unittest
import torch
from .path_operator import Field, ARMS, length, distance, kernels, transport, objective
from .test_disjoint import measurements
from .aperture_reader import Chord
from . import path_data as d


class PathTests(unittest.TestCase):
    def test_descent(self):
        torch.manual_seed(317)
        q = torch.randn(30, 16, dtype=torch.double, requires_grad=True)
        poles = torch.randn(30, 6, 16, dtype=torch.double)
        prob = torch.rand(30, 6, dtype=torch.double).softmax(1)
        radii = torch.rand_like(prob)+.002
        a = distance(q, poles, prob, radii)
        a.sum().backward()
        slope, _ = kernels(q.detach(), poles, prob, radii)
        torch.testing.assert_close(slope, q.grad*16)
        for tick in (1, 2, 3, 9):
            b = distance(transport(q, poles, prob, radii, tick), poles, prob, radii)
            self.assertTrue((b <= a + 1.e-12).all())
            a = b

    def test_front(self):
        p, y = measurements()
        ref = Chord("SelfScale")
        for name in ARMS:
            net = Field(name)
            for x, z in zip(ref.charts(p), net.charts(p)):
                torch.testing.assert_close(x, z)
            dc, start, end, unit, poles, prob, width = net.path(p)
            self.assertTrue((unit > 0.).all())
            self.assertTrue((width > 0.).all())
            self.assertTrue((poles[:, 0] == 0.).all())
            self.assertLess(float(end.mean(-1).abs().max()), 1.e-5)
            if name == "ScalarOnly":
                axis = start / length(start)
                torch.testing.assert_close((axis*end).mean(1, True)*axis, end, atol=1.e-5, rtol=1.e-5)
            mirror = p.clone()
            mirror[:, :75] *= -1
            torch.testing.assert_close(net(mirror), -net(p), rtol=1.e-5, atol=1.e-6)
            loss = objective(net, torch.cat((p, y), 1))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()))

    def test_inputs(self):
        for p, n in zip(d.PANELS, d.COUNTS):
            if p == "Rolls":
                self.assertEqual(len(d.SAMPLES), n)
            else:
                ids = [i for f in d.inventory() if f.panel == p for i, _, _ in d.work(f)]
                self.assertEqual(sorted(ids), list(range(n)))
