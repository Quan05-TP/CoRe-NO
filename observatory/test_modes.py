"""Small deterministic checks independent of all physical labels."""
import unittest

import torch

from evolve.panel import MASK
from .modes import ModalOperator, VARIANTS, _complex_mul, _fit_pole, _inverse


class ModalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(3902)
        self.xy = torch.tensor(MASK).nonzero()
        self.x = torch.randn(4, 5, 15)
        self.prior = torch.randn(4, 2, 100)

    def test_learnable(self):
        for arm in VARIANTS:
            m = ModalOperator(arm)
            p, scale = m(self.x, self.xy, self.prior)
            self.assertEqual(p.shape, (4, 2, 100))
            self.assertEqual(scale.shape, p.shape)
            self.assertTrue((scale > 0).all() and scale.isfinite().all())
            self.assertTrue(p.isfinite().all())
            p.square().mean().backward()
            for name, param in m.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, (arm, name))
                    self.assertTrue(param.grad.isfinite().all(), (arm, name))
            if arm == "full":
                for param in (m.shift, m.precision, m.prob, m.trust[-1].weight):
                    self.assertGreater(float(param.grad.abs().max()), 0)

    @torch.no_grad()
    def test_permutations_layouts_and_no_cross_sample_state(self):
        m = ModalOperator().double().eval()
        x, prior = self.x.double(), self.prior.double()
        perm = torch.randperm(15)
        xy = self.xy[None].repeat(4, 1, 1)
        xy[1] = 19 - xy[1]
        xy[2] = xy[2].flip(-1)
        xy[3, :3, 0] = 1
        p, u = m(x, xy, prior)
        q, v = m(x[:, :, perm], xy[:, perm], prior)
        torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(u, v, atol=1e-10, rtol=1e-10)
        for i in range(len(x)):
            a, b = m(x[i:i+1], xy[i], prior[i:i+1])
            torch.testing.assert_close(p[i], a[0])
            torch.testing.assert_close(u[i], b[0])
        a, b = m(x + 2., xy, prior + 2.)
        torch.testing.assert_close(a, p + 2.)
        torch.testing.assert_close(b, u)

    def test_dynamics_and_ablation(self):
        for arm in VARIANTS:
            m = ModalOperator(arm)
            d = m.diagnostics(self.x, self.xy, self.prior)
            torch.testing.assert_close(d["weights"].sum(1), torch.ones(4))
            self.assertTrue((d["poles"].square().sum(-1) <= 1.00001).all())
            self.assertEqual(d["motion_scale"].shape, (4, 100))
            for key in ("motion_scale", "noise_gain", "spread"):
                self.assertTrue((d[key] > 0).all())
            self.assertEqual(d["weights"].shape[1], 1 if arm == "single" else 8)
            if arm == "static":
                torch.testing.assert_close(d["poles"][0], d["poles"][1])
            if arm == "full":
                self.assertGreater(float((d["poles"][0]-d["poles"][1]).abs().max()), .01)
            if arm == "direct":
                a, _ = m(self.x, self.xy, self.prior)
                b, _ = m(self.x, self.xy, self.prior * 0.)
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(a, d["modal"])

    def test_inverse_and_pole_exact_subproblems(self):
        h = torch.randn(2, 3, 15, 10, dtype=torch.float64) / 3
        eye = torch.eye(10, dtype=h.dtype)
        ht = h.transpose(-1, -2)
        got = _inverse(h, .5, eye)
        expected = torch.linalg.solve(ht @ h + .5 * eye, ht)
        torch.testing.assert_close(got, expected)
        z = [torch.randn(2, 3, 5, 2)]
        pole = torch.tensor([.4, -.65]).expand_as(z[0])
        for _ in range(4):
            z.append(_complex_mul(z[-1], pole))
        got = _fit_pole(torch.stack(z, 2), pole*0, 0.)
        torch.testing.assert_close(got, pole)

    def test_unexcited_and_repeated_sensors(self):
        m = ModalOperator()
        q = torch.ones_like(self.x)
        p, u = m(q, self.xy*0, torch.ones_like(self.prior))
        torch.testing.assert_close(p, torch.ones_like(p))
        self.assertTrue(u.isfinite().all())
        (p.square().mean()+u.mean()).backward()
        self.assertTrue(all(t.grad.isfinite().all() for t in m.parameters()))
        with self.assertRaises(ValueError):
            m(q[:, :4], self.xy)

    def test_conditional_noise_gain(self):
        # Explicit derivative of a centered 75-reading linear forecast.
        l = torch.randn(15)
        z = torch.randn(5, 15, requires_grad=True)
        f = z.mean() + l @ (z[-1] - z.mean())
        g, = torch.autograd.grad(f, z)
        expected = l.square().sum() + (1-l.sum().square())/75
        torch.testing.assert_close(g.square().sum(), expected)


if __name__ == "__main__":
    unittest.main()
