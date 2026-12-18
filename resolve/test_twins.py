import tempfile
from pathlib import Path
import unittest

import numpy as np

from resolve import twins


class TwinTest(unittest.TestCase):
    def test_exact_equality_and_control(self):
        a = twins.generate()
        self.assertEqual(a["readings"].shape, (2, 5, 15))
        self.assertEqual(a["revealed_readings"].shape, (2, 5, 15))
        self.assertEqual(a["y"].shape, (2, 2, 100))
        for layout in ("sites", "revealed_sites"):
            sites = a[layout]
            self.assertEqual(len(np.unique(sites, axis=0)), 15)
            self.assertFalse(((sites >= 5) & (sites < 15)).all(1).any())
        self.assertLess(5 * twins.SPEED, np.min(abs(a["sites"][:, 0] - 9)))
        np.testing.assert_array_equal(*a["readings"])
        self.assertGreater(a["readings"].std(), 0.)
        np.testing.assert_array_equal(*a["revealed_readings"][:, 0])
        order = [1, 0]
        signs = twins.revealed_sign(a["revealed_readings"][order], a["revealed_sites"])
        np.testing.assert_array_equal(signs, [-1., 1.])

    def test_bounds(self):
        y = twins.generate()["y"]
        values = ((y, .4466629008500403), (y[:, 1]-y[:, 0], .36182739203816044))
        for targets, rmse in values:
            bound = twins.lower_bound(targets)
            self.assertAlmostEqual(bound["rmse"], rmse)
            center = targets.mean(0)
            for pred in (center, targets[0], np.random.default_rng(23).normal(size=center.shape)):
                per_item = ((targets - pred)**2).reshape(2, -1).mean(1)
                self.assertAlmostEqual(per_item.mean(), bound["mse"] + np.mean((pred-center)**2))
                self.assertGreaterEqual(np.sqrt(per_item).mean() + 1.e-14, rmse)
            np.testing.assert_allclose(((targets-center)**2).reshape(2, -1).mean(1), bound["mse"])

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic"
            twins.export(path)
            for filename in ("ring.npz", "revealed.npz"):
                with np.load(path / filename, allow_pickle=False) as z:
                    self.assertEqual(set(z.files), {"readings", "sites"})
            with np.load(path / "targets.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["y"], twins.generate()["y"])


if __name__ == "__main__":
    unittest.main()
