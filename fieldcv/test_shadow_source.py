"""Independent checks of the unknown-source Poisson counterexample."""
from unittest import TestCase, main

import numpy as np

from .shadow_source import CENTER, boundary, bound, fields, identify, report


class ShadowSourceTest(TestCase):
    def test_identical_observations_and_different_sources(self):
        t = np.linspace(0., 1., 111)
        np.testing.assert_array_equal(boundary(t, -1), boundary(t, 1))
        rng = np.random.default_rng(7401)
        x, y = rng.uniform(size=(2, 1024))
        np.testing.assert_array_equal(fields(x, y/2., -1), fields(x, y/2., 1))
        self.assertAlmostEqual(report()["source_gap_at_center"], 200.)

    def test_second_order_poisson_residual(self):
        for sign in (-1, 1):
            rms = []
            for n in (128, 256, 512):
                t = np.linspace(0., 1., n+1)
                u, f, _, _ = fields(t[None, :], t[:, None], sign)
                stencil = (4.*u[1:-1, 1:-1] - u[1:-1, 2:] - u[1:-1, :-2]
                           - u[2:, 1:-1] - u[:-2, 1:-1]) * n*n
                residual = stencil - f[1:-1, 1:-1]
                rms.append(np.sqrt(np.mean(residual**2)))
            ratios = np.asarray(rms[:-1]) / rms[1:]
            self.assertTrue(((ratios > 3.3) & (ratios < 4.2)).all(), rms)

    def test_upper_half_bound_and_single_sensor(self):
        t = (np.arange(384) + .5)/384.
        x, y = t[None, :], .5 + .5*t[:, None]
        a, b = (fields(x, y, sign)[0] for sign in (-1, 1))
        half_distance = .5*np.sqrt(np.mean((a-b)**2))
        self.assertAlmostEqual(half_distance, bound(), places=8)
        self.assertGreater(bound(), 0.)
        for sign in (-1, 1):
            reading = fields(*CENTER, sign)[0]
            self.assertEqual(identify(reading), sign)
        self.assertEqual(report()["two_candidate_rmse_after_sensor"], 0.)
        with self.assertRaises(ValueError):
            identify(.75)


if __name__ == "__main__":
    main()
