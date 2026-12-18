"""Synthetic neighborhood and geometry-cache checks."""
import unittest

import numpy as np

from . import context


class ContextTest(unittest.TestCase):
    def test_axial_stencil_and_no_self(self):
        xy = np.indices((7, 7)).reshape(2, -1).T/6.
        f = np.zeros((49, 6))
        f[:, 0] = np.arange(49)
        f[:, 2] = f[:, 0]**2
        out = context.extend(f, xy, xy[24:25], f[24:25])
        d = np.array([17., 23., 25., 31.])
        v = np.column_stack((d, -d*d))
        self.assertEqual(out.shape, (1, 8))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[0, :2], v.mean(0))
        np.testing.assert_allclose(out[0, 4:6], np.sqrt((v*v).mean(0)))
        f[24, 0] = 1.e6
        changed = context.extend(f, xy, xy[24:25], f[24:25])
        np.testing.assert_array_equal(changed, out)

    def test_irregular_against_brute_force(self):
        rng = np.random.default_rng(990)
        xy, f = rng.random((94, 2)), rng.normal(size=(94, 6))
        target = np.vstack((xy[:4], rng.random((5, 2))))
        z = np.zeros((len(target), 6))
        out = context.extend(f, xy, target, z)
        v = f[:, [0, 5]]-f[:, [1, 2]]
        for i, q in enumerate(target):
            d = np.linalg.norm(xy-q, axis=1)
            d[d < 1.e-7] = np.inf
            near = v[d.argsort()[:4]]
            ratio = d/d.min()
            a = np.exp(-ratio**2/8.)*(ratio <= 6.)
            a /= a.sum()
            ref = np.r_[near.mean(0), a@v, np.sqrt((near**2).mean(0)), np.sqrt(a@(v**2))]
            np.testing.assert_allclose(out[i], ref, atol=1.e-6)
        idx = rng.permutation(len(f))
        np.testing.assert_array_equal(context.extend(f[idx], xy[idx], target, z), out)
        np.testing.assert_array_equal(context.extend(f, xy, target[::-2], z[::-2]), out[::-2])

    def test_cache_holds_no_predicted_values_and_duplicates_are_combined(self):
        xy = np.array([[.1, .2], [.1, .2], [.9, .8], [.5, .5]])
        f = np.zeros((len(xy), 6))
        f[:, 0] = [3., 5., 8., -3.]
        context._weights.cache_clear()
        out = context.extend(f, xy, xy[-1:], f[-1:])
        self.assertEqual(out[0, 0], 6.)
        new = context.extend(-2.*f, xy, xy[-1:], f[-1:])
        self.assertEqual(context._weights.cache_info().hits, 1)
        np.testing.assert_array_equal(out[:, :4]*-2., new[:, :4])
        np.testing.assert_array_equal(out[:, 4:]*2., new[:, 4:])
        with self.assertRaises(ValueError):
            context.extend(f[:2], xy[:2], xy[:1], f[:1])
        with self.assertRaises(ValueError):
            context.extend(f, xy, xy, f[:, :5])


if __name__ == "__main__":
    unittest.main()
