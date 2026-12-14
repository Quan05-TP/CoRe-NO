"""CPU tests on synthetic, already normalized inputs. No datasets required."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from followup.innovation import Intervention, Innovation, fold, shrink
from network import ResponseOperator


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


def walls():
    x = torch.zeros(15, 240, 9)
    theta = torch.arange(240)*torch.pi/120
    x[..., 0] = .5 + .06*theta.cos()
    x[..., 1] = .5 + (.01 + .005*torch.rand(15, 1))*theta.sin()
    x[..., 2] = 1
    # Three distinct inflows per driver fold, safely away from rounding ties.
    x[..., 3] = (torch.arange(15)[:, None]+.25)/37
    x[..., 5:7] = torch.stack((theta.cos(), theta.sin()), -1)
    x[:, 7::15, 7] = 1
    x[:, 7::15, 8] = torch.randn(15, 16)
    return x


def train(x):
    return SimpleNamespace(task='AR', name='train', din=9, dout=4,
                           observations=lambda idx: x[idx].numpy())


class TestIntervention(unittest.TestCase):
    @torch.no_grad()
    def test_fixed_weight_switches(self):
        torch.manual_seed(23)
        for task, n, din, dout in [('LDC', 90, 3, 3), ('HX', 100, 5, 4), ('AR', 240, 9, 4)]:
            with self.subTest(task=task):
                x = walls() if task == 'AR' else torch.rand(15, n, din)
                q = torch.rand(2, 5, 2)
                # Shared source episodes as in batched evaluation.
                ctx = dict(x=x[2:4], q=torch.rand(2, 7, 2), y=torch.randn(2, 7, dout))
                ctx = {k: v.unsqueeze(0).expand(2, -1, -1, -1) for k, v in ctx.items()}
                x = x[:2]
                p = Intervention(din, dout, 8, 'P', task, rank=4, local=3)
                s = ResponseOperator(din, dout, 8, 'S', task, rank=4, local=3)
                s.load_state_dict(p.state_dict())
                full = p.moments(x, q, ctx)
                p.no_target = True
                cut = p.moments(x, q, ctx)
                self.assertGreater(full[1].sum().item(), 0)
                self.assertEqual(cut[1].count_nonzero().item(), 0)
                # Without target readings, only the private variance can change.
                self.assertEqual(torch.equal(full[0], cut[0]), task != 'AR')
                if task == 'AR':
                    blind = x.clone()
                    blind[..., 7:] = 0
                    blind_cut = p(blind, q, ctx)
                    p.no_target = False
                    self.assertTrue(torch.equal(p(blind, q, ctx), blind_cut))
                    p.no_target = True
                p.no_source = True
                both = p.moments(x, q, ctx)
                self.assertFalse(torch.equal(cut[0], both[0]))
                torch.testing.assert_close(both, s.moments(x, q, ctx), atol=0, rtol=0)
                p.no_target = p.no_source = False
                torch.testing.assert_close(p.moments(x, q, ctx), full, atol=0, rtol=0)
                p.mse_only = True
                y = torch.randn_like(full[0])
                torch.testing.assert_close(p.loss(x, q, ctx, y), (full[0]-y).square().mean())


class TestInnovation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.x = walls()
        self.model = Innovation(train(self.x), width=8)
        self.q = .45+.1*torch.rand(2, 6, 2)

    def test_training_only_and_taps(self):
        invalid = train(self.x)
        invalid.name = 'val'
        with self.assertRaises(ValueError):
            Innovation(invalid, width=8)
        self.x[0, 7, 7] = 0
        with self.assertRaises(ValueError):
            Innovation(train(self.x), width=8)

    def test_crossfit_excludes_entire_driver_fold(self):
        net = self.model
        taps = self.x[:, net.ids]
        groups = fold(taps)
        self.assertTrue(torch.equal(groups, torch.arange(15) % 5))
        for k in range(5):
            changed = self.x.clone()
            changed[groups == k, 7::15, 8] += 10
            other = Innovation(train(changed), width=8)
            # Evaluate the same unmodified probes in both fits.
            a, b = net.innovations(taps), other.innovations(taps)
            self.assertTrue(torch.equal(a[groups == k], b[groups == k]))
            self.assertFalse(torch.equal(a[groups != k], b[groups != k]))

    @torch.no_grad()
    def test_zero_innovation_and_missing_readings(self):
        net, x, q = self.model, self.x[:2], self.q
        base, update = net.parts(x, q)
        self.assertGreater(update.abs().sum().item(), 0)
        expected = x.clone()
        expected[..., 8] = 0
        expected[:, net.ids, 8] = -net.innovations(expected[:, net.ids])
        self.assertEqual(net.innovations(expected[:, net.ids]).count_nonzero().item(), 0)
        self.assertTrue(torch.equal(net(expected, q), base))
        a, b = net.parts(x, q, missing=True)
        self.assertTrue(torch.equal(a, base))
        self.assertEqual(b.count_nonzero().item(), 0)
        masked = x.clone()
        masked[..., 7] = 0
        # A masked pressure payload is ignored even when nonzero.
        a, b = net.parts(masked, q)
        self.assertEqual(b.count_nonzero().item(), 0)
        masked[..., 8] = 0
        self.assertTrue(torch.equal(net(masked, q), a))
        a, b = net.parts(x, q, permuted=True)
        self.assertTrue(torch.equal(a, base))
        self.assertFalse(torch.equal(b, update))
        net.alpha.zero_()
        self.assertTrue(torch.equal(net(x, q), base))

    def test_anchor_gradients_and_training_step(self):
        net, x, q = self.model, self.x[:2], self.q
        y = torch.randn(2, 6, 4)
        base, delta = net.parts(x, q)
        anchor = list(net.anchor.parameters())
        ref = torch.autograd.grad((y-base).square().mean(), anchor)
        net.loss(x, q, None, y).backward()
        for p, g in zip(anchor, ref):
            torch.testing.assert_close(p.grad, g, rtol=0, atol=0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        torch.optim.SGD(net.parameters(), lr=.01).step()
        new_base, new_delta = net.parts(x, q)
        self.assertFalse(torch.equal(new_base, base))
        self.assertFalse(torch.equal(new_delta, delta))

    def test_shrink(self):
        cross = np.array([[2., -1., .5, 0., 0.], [2., -1., .5, 2., 0.]])
        energy = np.array([[1., 1., 2., 2., 0.]] * 2)
        np.testing.assert_allclose(shrink(cross, energy), [1., 0., .25, 0., 0.])
        for wrong in (energy[:1], energy[:, :-1]):
            with self.assertRaises(ValueError):
                shrink(cross[:len(wrong)], wrong)


if __name__ == '__main__':
    unittest.main()
