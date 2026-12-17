"""No benchmark labels or external files are needed."""
import unittest
import numpy as np
from .observability import power, multiscale_power, ambiguity_pair


class ObservabilityChecks(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[.2, .2], [.7, .2], [.4, .8], [.2, .2]])
        self.q = np.array([[.35, .4], [.65, .6]])

    def test_one_site_and_length_dependence(self):
        lengths = (.05, .15, .45)
        p = multiscale_power(self.x[:1], self.q, lengths)
        self.assertEqual(p.shape, (3, 2))
        expected = np.sqrt(-np.expm1(-((self.q-self.x[0])**2).sum(1)
                                    / np.asarray(lengths)[:, None]**2))
        np.testing.assert_allclose(p, expected)
        self.assertTrue((p[0] > p[-1]).all())

    def test_repeat_permutation_and_resolution(self):
        np.testing.assert_array_equal(power(self.x, self.x), 0.)
        base = power(self.x, self.q)
        np.testing.assert_allclose(base, power(self.x[:3][::-1], self.q))
        near = np.vstack([self.x, self.x[0]+1.e-14])
        result = power(near, self.q)
        np.testing.assert_allclose(result, base, atol=1.e-10)
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue((base <= power(self.x[:1], self.q)+1.e-12).all())

    def test_matches_direct_solve(self):
        from scipy.spatial.distance import cdist
        kernel = lambda a, b: np.exp(-cdist(a, b)**2/(2*.3**2))
        x = self.x[:3]
        k = kernel(x, self.q)
        np.testing.assert_allclose(power(x, self.q, .3)**2,
                                   1.-(k*np.linalg.solve(kernel(x, x), k)).sum(0))

    def test_compatible_pair(self):
        y = np.array([.1, .2, -.05, .1])
        query = self.q[0]
        ev = np.vstack((self.x, query))
        result = ambiguity_pair(self.x, query, ev, .23, values=y)
        for key in ("minus", "plus"):
            np.testing.assert_allclose(result[key][:-1], y, atol=1.e-11)
        self.assertEqual(result["unique_sites"], 3)
        self.assertLess(result["max_sample_error"], 1.e-11)
        self.assertGreater(result["half_gap"], 0.)
        self.assertAlmostEqual((result["plus"][-1]-result["minus"][-1])/2,
                               result["half_gap"])
        self.assertAlmostEqual((result["plus"][-1]+result["minus"][-1])/2,
                               result["target_center"])
        self.assertLess(result["half_gap"], result["power"])
        # Independently check both witness norms on the finite span.
        from scipy.spatial.distance import cdist
        sites = ev[[0, 1, 2, 4]]
        gram = np.exp(-cdist(sites, sites)**2/(2*.23**2))
        for key in ("minus", "plus"):
            field = result[key][[0, 1, 2, 4]]
            self.assertAlmostEqual(field @ np.linalg.solve(gram, field), 1.)

    def test_known_site_and_zero_design(self):
        empty = np.empty((0, 2))
        np.testing.assert_equal(power(empty, self.q), np.ones(2))
        self.assertEqual(power(self.x, empty).shape, (0,))
        known = ambiguity_pair(self.x, self.x[1], self.q)
        self.assertEqual(known["half_gap"], 0.)
        np.testing.assert_array_equal(known["minus"], known["plus"])
        both = ambiguity_pair(empty, self.q[0], self.q, radius=2.)
        self.assertAlmostEqual(both["minus"][0], -2.)
        self.assertAlmostEqual(both["plus"][0], 2.)

    def test_invalid_observations(self):
        for a in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                power(self.x, self.q, a)
        for values in ([.1, .2, .1, .2], [2., 0., 0., 2.]):
            with self.assertRaises(ValueError):
                ambiguity_pair(self.x, self.q[0], self.q, values=values)
        with self.assertRaises(ValueError):
            power(self.x, [[np.nan, 0.]])


if __name__ == "__main__":
    unittest.main()
