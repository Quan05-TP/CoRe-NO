"""Checks for case weighting and the response step."""
import unittest

import numpy as np

if __package__:
    from .risk import simplex, aggregate, calibrate
else:
    from risk import simplex, aggregate, calibrate


class TestRisk(unittest.TestCase):
    def test_nested_groups(self):
        err = np.array([0., 2., 9., 7., 13.])[:, None, None]
        group = ['A', 'A', 'A', 'B', 'B']
        station = ['1', '1', '2', '1', '2']
        np.testing.assert_allclose(aggregate(err, group, station).ravel(), [5., 10.])

    def test_simplex(self):
        np.testing.assert_allclose(simplex(np.diag([1., 2., 4.])), [4/7, 2/7, 1/7])
        np.testing.assert_allclose(simplex(np.array([[1., 2.], [2., 5.]])), [1., 0.])
        with self.assertRaises(ValueError):
            simplex(np.array([[np.nan]]))

    def test_no_response(self):
        arr = np.random.default_rng(92).normal(size=(23, 2, 3))
        for r in calibrate(arr[..., None]*arr[..., None, :], 3):
            self.assertEqual(r['step'], 0.)
            np.testing.assert_array_equal(r['risk'], r['blind'])

    def test_uncertain_and_consistent_gain(self):
        # For channel 0 the apparent improvement occurs in just one group.
        err = np.ones((16, 2, 2))
        err[0, 0, 1] = 0.
        err[:, 1, 1] = .1
        uncertain, stable = calibrate(err[..., None]*err[..., None, :], 1)
        self.assertGreater(uncertain['raw'][1], .9)
        self.assertLess(uncertain['conservative_b'], 0.)
        np.testing.assert_array_equal(uncertain['risk'], [1., 0.])
        self.assertGreater(stable['risk'][1], .9)
        self.assertAlmostEqual(sum(stable['risk']), 1.)

    def test_missing_background_or_groups(self):
        for n, blind in [(1, 1), (3, 0), (4, 3)]:
            with self.assertRaises(ValueError):
                calibrate(np.ones((n, 1, 2, 2)), blind)


if __name__ == '__main__':
    unittest.main()
