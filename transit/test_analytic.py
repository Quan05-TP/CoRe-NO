"""Offline invariants for the analytic drift controls."""
import unittest

import numpy as np

from evolve import panel
from pathway import cone
from transit import analytic


class AnalyticTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(43)
        self.q = rng.normal(size=(3, 5, 20, 20))

    def test_mask_and_batch_independence(self):
        original = self.q.copy()
        ref = analytic.predict(self.q)
        np.testing.assert_array_equal(original, self.q)
        self.assertEqual(tuple(ref), analytic.ARMS)
        self.q[:, :, ~panel.MASK] = np.nan
        single = analytic.predict(self.q[1:2])
        for name, panel_out in ref.items():
            self.assertEqual(panel_out.shape, (3, 2, 100))
            self.assertEqual(panel_out.dtype, np.float64)
            self.assertTrue(np.isfinite(panel_out).all())
            np.testing.assert_allclose(single[name], panel_out[1:2], atol=1.e-10)

    def test_common_midpoint_and_scale(self):
        mid = cone.predict(self.q)["Cone"].mean(1)
        baseline = analytic.predict(self.q)
        scaled = analytic.predict(2.5*self.q-3.)
        constant = analytic.predict(np.full_like(self.q, 7.))
        for name, value in baseline.items():
            np.testing.assert_allclose(value.mean(1), mid, atol=1.e-10)
            np.testing.assert_allclose(scaled[name], 2.5*value-3., atol=1.e-10)
            np.testing.assert_allclose(constant[name], 7.)

    def test_exclude_destination_from_exterior_proposals(self):
        rings, pulses = analytic._kernels()
        for m in [*rings, *(u for p in pulses for u in p[1:])]:
            self.assertEqual(m.shape, (15, 115))
            np.testing.assert_array_equal(m[:, :15].diagonal(), 0.)

    def test_orientation_and_disagreement(self):
        x = np.ones((2, 1))
        forecasts = [x, -x]
        scores = [x, -x]
        primary, flat, reverse = analytic._pool(forecasts, scores, 1., .4, directed=True)
        self.assertTrue((primary < 0.).all())
        np.testing.assert_allclose(primary, -reverse)
        np.testing.assert_allclose(flat, 0.)
        self.assertTrue((reverse < np.tanh(1.)).all())
        phase, _, anti = analytic._pool(forecasts, scores, 1., .4, directed=False)
        np.testing.assert_allclose(phase, reverse)
        np.testing.assert_allclose(phase, -anti)

    def test_input_errors(self):
        for shape in ((0, 5, 20, 20), (1, 4, 20, 20), (5, 20, 20)):
            with self.assertRaises(ValueError):
                analytic.predict(np.zeros(shape))
        self.q[:, :, panel.MASK] = np.nan
        with self.assertRaises(ValueError):
            analytic.predict(self.q)


if __name__ == "__main__":
    unittest.main()
