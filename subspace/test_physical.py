"""Check held-out sensor innovations and query isolation."""
import unittest
import numpy as np

from candidate import physics
from evolve import panel
from latent import bank
from . import physical


class PhysicalTest(unittest.TestCase):
    def test_probe_residuals(self):
        # Compare the projected-precision shortcut to explicit leave-out fits.
        xy = np.argwhere(panel.MASK)
        obs = np.column_stack((np.tile(xy, (5, 1)), np.repeat(np.arange(5), 15)))
        pairs, inv = np.unique((obs[:, None]-obs).reshape(-1, 3), axis=0,
                               return_inverse=True)
        folds = physical._folds().reshape(72, 75, 5, 15)
        for i, (v, noise) in enumerate(physics._laws(pairs.T.astype(float))):
            if i not in (0, 32, 48, 71):
                continue
            cov = v[inv].reshape(75, 75)+noise*np.eye(75)
            for k in range(5):
                hide = np.arange(75) % 5 == k
                coeff = bank._condition(cov[~hide][:, ~hide], cov[~hide][:, hide])[0]
                expected = np.eye(75)[:, hide]
                expected[~hide] = -coeff
                np.testing.assert_allclose(folds[i, :, k], expected, atol=1.e-7)

    def test_isolation(self):
        q = np.random.default_rng(129).standard_normal((4, 5, 20, 20))
        expected = physical.predict(q)
        self.assertEqual(tuple(expected), physical.ARMS)
        q[:, :, ~panel.MASK] = np.nan
        q[2:] = 2.
        got = physical.predict(q)
        scaled = physical.predict(3*q-1)
        for name in physical.ARMS:
            self.assertEqual(got[name].shape, (4, 2, 100))
            self.assertEqual(got[name].dtype, np.float64)
            np.testing.assert_allclose(got[name][:2], expected[name][:2], atol=1.e-8)
            np.testing.assert_allclose(got[name][2:], 2., atol=1.e-8)
            np.testing.assert_allclose(scaled[name], 3*got[name]-1, atol=1.e-8)
        q[0, 0, panel.MASK] = np.nan
        with self.assertRaises(ValueError):
            physical.predict(q)


if __name__ == "__main__":
    unittest.main()
