"""Synthetic tests. No benchmark files are needed or opened."""
from types import SimpleNamespace
import unittest

import numpy as np

from zero423.followup.geometry import Geometry, _cavity


def source(task):
    gen = np.random.default_rng(129)
    angles = np.arange(24) * (2.*np.pi/24) + .02
    radius = .36 + .03*np.cos(3*angles)
    a = .5 + radius[:, None]*np.column_stack((np.cos(angles), np.sin(angles)))
    n = 96
    z = gen.uniform(-1., 1., size=n)
    if task == 'LDC':
        x = np.zeros((n, 90, 3), dtype=np.float32)
        x[..., 2] = z[:, None]
        base = np.column_stack((-3.+2.*radius**2, .1+radius**2, 2.*radius))
    else:
        wall = .5 + .5*np.column_stack((np.cos(angles[::2]), np.sin(angles[::2])))
        a = np.vstack((a, wall))
        x = np.zeros((n, 100, 5), dtype=np.float32)
        x[..., 2] = np.sin(np.linspace(0., np.pi, 100))
        x[..., 3] = z[:, None]
        base = np.column_stack((4.+a[:, 0], a[:, 1]-.5, a[:, 0]-.5, 2.-a[:, 0]))
        base[-len(wall):, 1:] = 0.
    y = ((1.+.15*z[:, None, None])*base).astype(np.float32)
    return SimpleNamespace(task=task, name='train', q=a.astype(np.float32), y=y, x=x,
                           mask=None, ym=y.mean((0, 1)), ys=y.std((0, 1)),
                           observations=lambda index: x[index])


class TestGeometry(unittest.TestCase):
    def test_rejects_invalid_source(self):
        tr = source('HX')
        tr.name = 'holdout'
        with self.assertRaises(ValueError):
            Geometry(tr)
        tr.name = 'train'
        tr.q[0] = .5
        with self.assertRaises(ValueError):
            Geometry(tr)

    def test_radial_law(self):
        tr = source('LDC')
        q = np.array([[.5, .5], [.45, .6], [.63, .53]])
        r = np.linalg.norm(q-.5, axis=1)
        base = np.column_stack((-3.+2.*r*r, .1+r*r, 2.*r))
        W = _cavity(tr.q.astype('f8'), q)
        factor = 1.+.15*tr.x[:, 0, 2]
        reference = factor[:, None, None] * base
        np.testing.assert_allclose(np.einsum('cqa,nac->nqc', W, tr.y), reference, atol=3.e-6)
        model = Geometry(tr)
        out = model.predict(tr.x, q)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out*tr.ys + tr.ym, reference, atol=.001)

    def test_mirror_and_wall(self):
        tr = source('HX')
        model = Geometry(tr)
        self.assertEqual(model.wall.sum(), 12)
        q = np.array([[.45, .57], [.45, .43], [.51, .50], [.5, 1.]])
        raw = model.predict(tr.x, q)*tr.ys + tr.ym
        np.testing.assert_allclose(raw[:, 0], raw[:, 1]*[1, -1, 1, 1], atol=1.e-6)
        np.testing.assert_allclose(raw[:, 2, 1], 0., atol=1.e-6)
        np.testing.assert_allclose(raw[:, 3, 1:], 0., atol=1.e-6)

    def test_probe_interpolation_and_permutation(self):
        for task in ('HX', 'LDC'):
            tr = source(task)
            xp = tr.x[:8]
            model = Geometry(tr)
            out = model.predict(xp, tr.q)
            np.testing.assert_allclose(out*tr.ys+tr.ym, tr.y[:8], atol=.003)
            reverse = model.predict(xp[::-1], tr.q[::-2])
            np.testing.assert_allclose(reverse, out[::-1, ::-2], atol=2.e-6)
            tr.q, tr.y = tr.q[::-1], tr.y[:, ::-1]
            rev = Geometry(tr).predict(xp, tr.q)
            np.testing.assert_allclose(rev, out[:, ::-1], atol=2.e-6)
            with self.assertRaises(ValueError):
                model.predict(xp, tr.q[None])

    def test_bulk_without_wall_samples(self):
        tr = source('HX')
        tr.q, tr.y = tr.q[:-12], tr.y[:, :-12]
        model = Geometry(tr)
        self.assertFalse(model.wall.any())
        self.assertTrue(np.isfinite(model.predict(tr.x, tr.q)).all())


if __name__ == '__main__':
    unittest.main()
