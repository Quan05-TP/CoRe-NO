"""Small synthetic checks for the independent audit."""
import unittest

import numpy as np

from .physical_pairs import candidates, drivers, register, side, summarize


class PairTest(unittest.TestCase):
    def test_candidates_are_cross_group_cross_entity_and_eligible(self):
        x = np.arange(70)[:, None]
        g = np.arange(len(x))
        g[1] = g[0]
        e = [None]*len(x)
        e[2] = e[3] = "duplicate"
        keep = np.arange(len(x)) != 4
        nearest, controls, n = candidates(x, g, e, keep, np.random.default_rng(3))
        self.assertEqual(n, 69*68//2-2)
        self.assertEqual(len(controls), n)
        self.assertTrue(nearest <= controls)
        self.assertNotIn((0, 1), controls)
        self.assertNotIn((2, 3), controls)
        self.assertFalse(any(4 in pair for pair in controls))

    def test_mutual_registration_and_sparse_policy(self):
        a = np.column_stack((np.arange(5)/5, np.zeros(5)))
        b = a[[1, 0, 2, 3, 4]].copy()
        b[2:, 1] += .05
        y = np.stack((a, b))[:, :, :1]
        q = np.stack((a, b))
        stats = side(q, y, 0, 1, [np.arange(5)]*2, np.ones(1), "v", 2)
        self.assertEqual(stats["strict"]["v_common"], 2)
        self.assertFalse(stats["strict"]["v_valid"])
        self.assertTrue(stats["sparse"]["v_valid"])
        self.assertEqual(stats["exploratory"]["v_rmse"], 0.)
        self.assertEqual(len(register(a, a[:1])[0]), 1)

    def test_zero_station_ignores_panel_and_labels(self):
        x = np.array([[[0., 0., 3.], [1., 0., 2.]], [[1., 0., 2.], [0., 0., 3.]]])
        d = dict(x=x, xm=np.ones((2, 2), bool))
        _, distance, method = drivers(d, 0)
        self.assertEqual(method, "bidirectional")
        self.assertEqual(distance(0, 1)["driver"], 0.)

    def test_calibration_requires_registered_controls(self):
        row = dict(random=True, nearest=False, registered=True, driver=.1, visible_rmse=.2,
                   hidden_rmse=2., x_max=0., sx_max=0., visible_common=3, hidden_common=2,
                   visible_coverage=1., hidden_coverage=1.)
        self.assertIsNone(summarize([row], "strict")["union"]["hits"])
        pool = [dict(row, hidden_rmse=.2) for _ in range(30)]+[dict(row, random=False)]
        stats = summarize(pool, "strict")
        self.assertEqual(stats["union"]["hits"], 1)
        self.assertEqual(stats["hidden_threshold"], 1.)


if __name__ == "__main__":
    unittest.main()
