"""Check trace-only conditioning, offset equivariance and posterior risk."""
import unittest

import numpy as np

from evolve import panel
from latent import bank


class BankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = np.random.default_rng(66).normal(size=(3, 5, 20, 20))

    def test_exterior_only(self):
        x = self.q.copy()
        x[:, :, ~panel.MASK] = np.nan
        for mode in ("full", "no_trace", "no_direction", "no_shrink"):
            y, v, info = bank.predict(x, mode)
            self.assertEqual(y.shape, (3, 2, 100))
            self.assertEqual(y.shape, v.shape)
            self.assertTrue(np.isfinite(y).all() and np.isfinite(v).all() and (v >= 0).all())
            np.testing.assert_allclose(info["weights"].sum(1), 1.)
            np.testing.assert_allclose(y, bank.predict(self.q, mode)[0])
            if mode == "no_direction":
                signed = bank._bank(tuple(np.argwhere(panel.MASK).ravel()))[-1]
                self.assertTrue(signed.any())
                self.assertTrue((info["weights"][:, signed] == 0.).all())

    def test_inductive(self):
        y, v, _ = bank.predict(self.q)
        a, b, _ = bank.predict(2. - 3.*self.q[:1])
        np.testing.assert_allclose(a, 2. - 3.*y[:1], atol=1.e-8)
        np.testing.assert_allclose(b, 9.*v[:1], atol=1.e-8)

    def test_posterior_risk(self):
        mean, var, _ = bank.predict(self.q, "no_shrink")
        action, risk, _ = bank.predict(self.q)
        np.testing.assert_allclose(risk, var + (mean-action)**2, atol=1.e-10)

    def test_reject_invalid(self):
        x = self.q.copy()
        x[:, :, panel.MASK] = np.nan
        for z in (x, x[:, :3], x[:0]):
            with self.assertRaises(ValueError):
                bank.predict(z)
        with self.assertRaises(ValueError):
            bank.predict(self.q, "mystery")
        y, v, _ = bank.predict(np.ones_like(self.q))
        np.testing.assert_allclose(y, 1.)
        self.assertTrue(np.isfinite(v).all() and (v >= 0).all())
