import unittest

import numpy as np

from .sparse_pairs import probe, score


class SingleProbeTest(unittest.TestCase):
    def test_geometry_only_and_deterministic_tie_break(self):
        q = np.array([[.5, .5], [.5, .48], [.75, .49], [.25, .49], [.5, .499]])
        weights = np.array([1., 1., 1., 1., 0.])
        self.assertEqual(probe(q, weights), 3)
        q[2, 0] = .6
        self.assertEqual(probe(q, weights), 2)
        self.assertIsNone(probe(q, np.zeros(len(q))))

    def test_unmatched_points_have_no_score(self):
        result = score(np.array([[0., 0.], [.026, 0.]]), None, None, 0., 2., 1.)
        self.assertFalse(result["close"])
        self.assertIsNone(result["single_rmse"])
        self.assertFalse(result["hit"])

    def test_boundaries_and_fixed_control_threshold(self):
        xy = np.array([[0., 0.], [.025, 0.]])
        values = np.array([[1., 2.], [.75, 1.5]])
        scale = np.array([1., 2.])
        result = score(xy, values, scale, .25, 1., 1.2)
        self.assertEqual(result["single_rmse"], .25)
        self.assertTrue(result["close_hidden_ge_one_sd"])
        self.assertFalse(result["hit"])
        self.assertTrue(score(xy, values, scale, .25, 1.2, 1.2)["hit"])
        self.assertFalse(score(xy, values, scale, .251, 2., 1.2)["hit"])


if __name__ == "__main__":
    unittest.main()
