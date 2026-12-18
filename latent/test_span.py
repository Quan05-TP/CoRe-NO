import unittest
from importlib.util import find_spec

import numpy as np

from evolve import panel
from . import bank, span


class TestSpan(unittest.TestCase):
    def test_signed_bound_and_zero(self):
        x = np.array([[1., 1.], [0., 1.e-7], [0., 0.]])
        y = np.array([0., 1., 0.])
        p, info = span.project(x, y, False)
        self.assertEqual((info["rank"], info["strong_rank"]), (2, 1))
        self.assertGreater(info["scaled_weight_l1"], 1.e6)
        np.testing.assert_allclose(p["Span"], y, atol=1.e-12)
        self.assertLess(np.linalg.norm(p["Truncated"]), 1.e-6)
        p, info = span.project(x * 0, y * 0, False)
        self.assertEqual(info["rank"], 0)
        self.assertIsNone(span.metrics(p["Span"], y * 0)["relative_mse"])

    @unittest.skipUnless(find_spec("scipy"), "optional NNLS")
    def test_cone_and_best_law(self):
        x = np.array([[1., 0., 0.], [0., 3., 0.], [0., 0., 2.]])
        y = np.array([2., 3., -4.])
        p, d = span.project(x, y)
        np.testing.assert_allclose(p["Single"], [0., 3., 0.])
        np.testing.assert_allclose(p["Ray"], [0., 3., 0.])
        np.testing.assert_allclose(p["Cone"], [2., 3., 0.])
        np.testing.assert_allclose(p["Span"], y)
        self.assertLessEqual(d["cone_kkt"], 1.e-8)

    def test_bank_basis(self):
        q = np.random.default_rng(12).normal(size=(4, 5, 20, 20)).astype("f4")
        q[:, :, ~panel.MASK] = np.nan
        scale = np.arange(1, 5).reshape(-1, 1, 1)
        basis = span.laws(q, scale)
        raw, _, info = bank.predict(q, "no_shrink")
        delta = (raw[:, 1] - raw[:, 0]) * scale[:, 0]
        np.testing.assert_allclose(np.einsum("ijl,il->ij", basis, info["weights"]), delta, atol=1.e-10)
        rows, det = span.evaluate("CFD", range(4), q, scale, raw * scale, False)
        self.assertEqual(len(det), 4 * len(rows))
        self.assertLess(next(r["relative_mse"] for r in rows if r["method"] == "Span"), 1.e-16)
