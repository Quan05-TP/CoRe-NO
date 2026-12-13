"""Synthetic checks for the native-depth lake score hierarchy."""
import json
import unittest

import numpy as np

if __package__:
    from .lake_metric import lake_scores
else:
    from lake_metric import lake_scores


class LakeMetricTest(unittest.TestCase):
    def test_hierarchy(self):
        # Lake A has two stations with respective MSEs 2 and 10.
        # The first cell averages A and B, the second contains C only.
        result = lake_scores([[1], [3], [10], [4], [16]], list("AAABC"),
                             [1, 1, 2, 1, 1], [0, 0, 0, 0, 1], [3])
        self.assertEqual(result["mse_by_group"], {"A": [6], "B": [4], "C": [16]})
        self.assertEqual(result["groups"], 3)
        self.assertAlmostEqual(result["error"], np.sqrt(26/3))
        self.assertAlmostEqual(result["physical_rmse"][0], 3*np.sqrt(26/3))
        cell = result["weather_cell_balanced"]
        self.assertEqual(cell["cells"], 2)
        self.assertAlmostEqual(cell["error"], np.sqrt((5+16)/2))
        self.assertAlmostEqual(cell["physical_rmse"][0], 3*cell["error"])
        json.dumps(result, allow_nan=False)

    def test_local_cells_and_channels(self):
        # One lake spanning two cells, with a different profile count in each.
        result = lake_scores([[0, 4], [0, 4], [12, 4]], [7]*3,
                             [1]*3, ["a", "a", "b"], [2, 3])
        self.assertEqual(result["mse_by_group"], {"7": [4, 4]})
        self.assertEqual(result["physical_rmse"], [4, 6])
        self.assertAlmostEqual(result["weather_cell_balanced"]["error"], np.sqrt(5))

    def test_invalid(self):
        args = [[[1]], [1], [2], [3], [4]]
        for i, bad in [(0, [[-1]]), (0, [[np.nan]]), (0, [1]), (1, []),
                       (2, [1, 2]), (3, [np.inf]), (4, [0]), (4, [1, 2])]:
            with self.subTest(i=i, bad=bad), self.assertRaises(ValueError):
                lake_scores(*args[:i], bad, *args[i+1:])


if __name__ == "__main__":
    unittest.main()
