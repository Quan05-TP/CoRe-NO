import unittest
from unittest.mock import patch

import numpy as np

from resolve import placement as p


class PlacementTest(unittest.TestCase):
    def test_schur_matches_full_refit(self):
        # Include fast oscillatory, low-nugget and directed covariance laws.
        idx = [0, 18, 35, 43]
        laws = p.bank._laws
        def subset(delta):
            return [v for j, v in enumerate(laws(delta)) if j in idx]
        with patch.object(p.bank, "_laws", subset):
            estimated = np.stack(list(p.risks()))
        for site in (0, 1, 945, 4266, 4275):
            mask = p.positions(site)
            self.assertEqual(mask.sum(), 15)
            self.assertFalse(mask[5:15, 5:15].any())
            sites = tuple(np.argwhere(mask).ravel())
            var, lag = p.bank._bank(sites)[3:5]
            reference = np.column_stack((var.mean(1), (var[:, :100]+var[:, 100:]-2*lag).mean(1)))
            np.testing.assert_allclose(estimated[:, site], reference[idx], rtol=1e-8, atol=1e-9)

    def test_observation_isolation_and_restore(self):
        mask = p.positions(171)
        old = p.panel.MASK.copy()
        x = np.random.default_rng(41).normal(size=(3, 5, 20, 20))
        y = p.predict(x, mask)
        x[:, :, ~mask] = np.nan
        np.testing.assert_array_equal(y, p.predict(x, mask))
        with patch.object(p.bank, "predict", side_effect=ValueError("stop")):
            with self.assertRaises(ValueError):
                p.predict(x, mask)
        np.testing.assert_array_equal(old, p.panel.MASK)


if __name__ == "__main__":
    unittest.main()
