"""Synthetic tests for zero-interior continuous field prediction."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

if __package__:
    from .model import Anchor
else:
    from model import Anchor


def _view(task, variable=False):
    m, f, c = {'AR': (240, 9, 4), 'AA': (240, 9, 4), 'AG': (240, 9, 4),
               'CH': (128, 10, 1), 'HX': (100, 5, 4), 'LDC': (90, 3, 3),
               'LK': (90, 11, 1)}[task]
    rng = np.random.default_rng(162)
    n, k = 13, 15
    x = rng.standard_normal((n, m, f)).astype('f')
    if task in ('AR', 'AA', 'AG'):
        x[..., 7] = 0.
        x[:, 7::15, 7] = 1.
        x[..., 8] *= x[..., 7]
    q = rng.random((k, 2)).astype('f')
    mask = None
    if variable:
        q = rng.random((n, k, 2)).astype('f')
        mask = np.ones((n, k), bool)
        mask[:, -1] = False
    if task == 'LK':
        q[..., 0] = .5
    y = rng.standard_normal((n, k, c)).astype('f')
    return SimpleNamespace(x=x, observations=lambda ids: x[ids].copy(), name='train',
                           y=y, q=q, task=task, mask=mask, dout=c, din=f,
                           ym=np.zeros(c), ys=np.ones(c))


class TestAnchor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_forward_backward(self):
        for task in ('LDC', 'HX', 'CH', 'LK', 'AR', 'AA', 'AG'):
            with self.subTest(task=task):
                v = _view(task, task in ('LK', 'AR', 'AA', 'AG'))
                net = Anchor(v, width=16)
                x = torch.from_numpy(v.x[:3])
                q = torch.rand(3, 85, 2)
                self.assertEqual(net.features(x).shape, (3, 16))
                y = net(x, q, {})
                self.assertEqual(y.shape, (3, 85, v.dout))
                y.square().mean().backward()
                for p in net.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(p.grad.isfinite().all())

    def test_response_blinding(self):
        for task, col in (('CH', 9), ('AR', 8), ('AA', 8), ('AG', 8)):
            with self.subTest(task=task):
                v = _view(task)
                x = torch.tensor(v.x[:2])
                q = torch.rand(2, 25, 2)
                torch.manual_seed(44)
                blind = Anchor(v, response=False)
                full = Anchor(v)
                obs = x.clone()
                obs[..., col] += 100
                self.assertFalse(torch.equal(full(x, q), full(obs, q)))
                obs[..., col] = float('nan')
                torch.testing.assert_close(blind(x, q), blind(obs, q), atol=0, rtol=0)
                v.x[..., col] = float('nan')
                torch.manual_seed(44)
                alt = Anchor(v, response=False)
                torch.testing.assert_close(blind.state_dict(), alt.state_dict(), atol=0, rtol=0)
                # Power or sensor-layout information is preserved.
                obs[..., col-1] += 1
                self.assertFalse(torch.equal(blind(x, q), blind(obs, q)))

    def test_query_restriction_and_padding(self):
        v = _view('LK', True)
        torch.manual_seed(26)
        net = Anchor(v)
        v.y[~v.mask] = np.nan
        v.q[~v.mask] = np.nan
        torch.manual_seed(26)
        alt = Anchor(v)
        torch.testing.assert_close(net.state_dict(), alt.state_dict())
        x, q = torch.from_numpy(v.x[:2]), torch.rand(2, 4096, 2)
        with torch.no_grad():
            torch.testing.assert_close(net(x, q)[:, ::12], net(x, q[:, ::12]))
            torch.testing.assert_close(net(x[:1], q[:1]), net(x, q)[:1])
        v.name = 'val'
        with self.assertRaises(ValueError):
            Anchor(v)

    def test_constant_inputs(self):
        v = _view('LDC')
        v.y[:] = 1
        v.x[:] = 1
        v.q[:] = 1
        net = Anchor(v)
        y = net(torch.tensor(v.x[:2]), torch.ones(2, 14, 2))
        self.assertTrue(y.isfinite().all())


if __name__ == '__main__':
    unittest.main()
