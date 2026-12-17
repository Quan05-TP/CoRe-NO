"""Synthetic HX annulus checks. No evaluation data required."""
import unittest

import numpy as np
from .hx_deficit import calibration, maps, predict, pressure
from .hxldc_center import panel


def example():
    rng = np.random.default_rng(11)
    angles = np.linspace(.05, 2*np.pi, 15)
    a = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    a *= np.linspace(.68, 1., len(a))[:, None]
    x = rng.uniform(size=(12, 4, 5))
    s = dict(panel(x, .5+.5*a), y=rng.normal(size=(12, len(a), 4)))
    z = panel(rng.uniform(size=(3, 4, 5)), rng.uniform(.3, .7, (12, 2)))
    return a, s, z


class TestAnnulus(unittest.TestCase):
    def test_held_sites_excluded_from_entire_fold(self):
        a, _, _ = example()
        B, ids = calibration(a, "annulus", True)
        order = np.argsort(np.linalg.norm(a, axis=1))
        start = 0
        for pct in (.1, .2, .3):
            size = round(len(a)*pct)
            h = order[:size]
            np.testing.assert_array_equal(ids[start:start+size], h)
            self.assertFalse(B[:, start:start+size, h].any())
            start += size
        self.assertEqual(start, len(ids))

    def test_parity_and_wall_behavior(self):
        a, _, _ = example()
        b = np.array([[.1, .2], [.1, -.2], [1., 0.]])
        W = maps(a, b)
        np.testing.assert_allclose(W[:, 0], W[:, 1]*[1., -1., 1., 1.], atol=1.e-13)
        self.assertFalse(W[:, 2, :, 1:].any())
        self.assertFalse(W[:, :, -1, 1:].any())
        for mode in (False, True):
            np.testing.assert_allclose(pressure(a, b, mode).sum(2), 1., atol=1.e-12)

    def test_target_label_rejected_and_query_batch_independent(self):
        _, s, z = example()
        with self.assertRaises(ValueError):
            predict(s, dict(z, y=np.zeros((3, 12, 4))))
        p, info = predict(s, z)
        self.assertAlmostEqual(sum(info["pressure_weights"]), 1.)
        sub = {k: v[:1] for k, v in z.items()}
        q, _ = predict(s, sub)
        np.testing.assert_allclose(p[:1], q, atol=1.e-10)

    def test_removed_mode_only_changes_pressure(self):
        _, s, z = example()
        a, _ = predict(s, z)
        b, _ = predict(s, z, mode=False)
        np.testing.assert_allclose(a[:, :, 1:], b[:, :, 1:], atol=1.e-12)
        self.assertGreater(np.linalg.norm(a[:, :, 0]-b[:, :, 0]), .01)


if __name__ == "__main__":
    unittest.main()
