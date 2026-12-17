"""Unit checks on synthetic arrays, with no dataset access."""
import unittest

import numpy as np

from .airfoil_audit import errors, rematch, transform


class AirfoilTest(unittest.TestCase):
    def test_inflow_rotation_and_units(self):
        y = np.array([[1., 0., 2., .25], [0., 1., 1., 2.]])
        expected = np.array([[0., 2., 8., .5], [-2., 0., 4., 4.]])
        z = transform(y, np.pi/2, 2.)
        np.testing.assert_allclose(z, expected, atol=1e-15)
        np.testing.assert_allclose(transform(z, -np.pi/2, .5), y, atol=1e-15)

    def test_registration_radius_and_common_speed(self):
        q = np.array([[.1, .2], [.2, .2], [.3, .2]])
        b = q.copy()
        b[:, 0] += [.0005, .003, .02]
        a_field = np.ones((3, 4))
        b_field = transform(a_field, np.pi/2, 2.)
        rows = list(rematch((q, b), (a_field, b_field), np.array([[1., 0.], [0., 2.]]),
                            np.ones(4), np.ones(4), "visible"))
        self.assertEqual([r["common"] for r in rows], [3, 2, 2, 1, 0])
        self.assertAlmostEqual(rows[0]["max_chord_distance"], .16)
        self.assertGreater(rows[0]["raw_rmse"], 0.)
        self.assertAlmostEqual(rows[0]["both_rmse"], 0.)
        self.assertAlmostEqual(rows[0]["dimensionless_rmse"], 0.)
        self.assertNotIn("raw_rmse", rows[-1])

    def test_viscosity_only(self):
        delta = np.array([[0., 0., 0., 3.], [0., 0., 0., 0.]])
        row = errors(delta, np.ones(4), "raw")
        self.assertEqual(row["raw_nut_mse_fraction"], 1.)
        self.assertEqual(row["raw_no_nut_rmse"], 0.)
        self.assertEqual(row["raw_largest_point_mse_fraction"], 1.)


if __name__ == "__main__":
    unittest.main()
