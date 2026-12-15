"""Train-only checks for the fixed-probe extension."""
from types import SimpleNamespace
import json
import unittest

import numpy as np
import torch

if __package__:
    from .extend import Extension
else:
    from extend import Extension


def setUpModule():
    threads = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, threads)
    torch.set_num_threads(1)


def _data():
    rng = np.random.default_rng(22168)
    radius = np.linspace(.20, .49, 48)
    angle = rng.uniform(0., 2*np.pi, len(radius))
    a = .5 + np.stack((radius*np.cos(angle), radius*np.sin(angle)), axis=1)
    # Physical trend crosses zero only for the first output.
    alpha = np.linspace(-1., 1., 33)[:, None]
    y = np.stack(((6+alpha)*radius, 4 + radius**2 + alpha*radius), -1)
    return SimpleNamespace(q=a, y=y, ym=y.mean((0, 1)), ys=y.std((0, 1)),
                           name='train', mask=None)


class TestExtension(unittest.TestCase):
    def test_physical_origin_and_separate_fluctuations(self):
        tr = _data()
        e = Extension(tr, 'cpu')
        json.dumps(e.diagnostics, allow_nan=False)
        self.assertEqual(e.choices[0][0], 'origin')
        self.assertEqual(e.choices[0][1], 'radial2')
        self.assertEqual(e.choices[1][1], 'origin')
        v = torch.tensor((tr.y-tr.ym)/tr.ys)
        center = e.at(torch.full((1, 2), .5), v).numpy() * tr.ys + tr.ym
        np.testing.assert_allclose(center[:, 0], np.tile([0., 4.], (len(v), 1)), atol=1.e-5)

    def test_cardinality_and_query_consistency(self):
        tr = _data()
        e = Extension(tr, 'cpu')
        g = torch.Generator().manual_seed(7)
        v = torch.randn(3, len(tr.q), 2, generator=g, requires_grad=True)
        torch.testing.assert_close(e.at(torch.tensor(tr.q), v), v, atol=0., rtol=0.)
        q = torch.rand(3, 4096, 2, generator=g)
        out = e.at(q, v)
        self.assertEqual(tuple(out.shape), (3, 4096, 2))
        torch.testing.assert_close(e.at(q[:, :20], v), out[:, :20])
        out.mean().backward()
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_vertical_gap_and_refusal(self):
        tr = _data()
        tr.q[:, 0] = np.linspace(.01, .99, len(tr.q))
        tr.q[:, 1] = np.r_[np.linspace(.01, .36, 24), np.linspace(.64, .99, 24)]
        tr.y = np.broadcast_to(tr.q[:, 1:2], (len(tr.y), len(tr.q), 2)).copy()
        e = Extension(tr, 'cpu')
        self.assertEqual(e.diagnostics['direction'], 'y')
        self.assertEqual(e.choices[1], ['idw', 'idw'])
        tr.name = 'val'
        with self.assertRaises(ValueError):
            Extension(tr, 'cpu')
        tr.name = 'train'
        tr.q[0] = tr.q[1]
        with self.assertRaises(ValueError):
            Extension(tr, 'cpu')


if __name__ == '__main__':
    unittest.main()
