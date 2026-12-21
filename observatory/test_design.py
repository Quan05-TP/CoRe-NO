"""Check grouped acquisition, budget, masks and the Schur update."""
import unittest

import numpy as np

from evolve.panel import MASK
from . import design


class DesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(409)
        cls.x = rng.normal(size=(32,5,20,20))
        cls.y = rng.normal(size=(32,2,10,10))
        cls.domains = np.array(["first", "second"] * 16)
        cls.bank = design.layouts(cls.x, cls.y, cls.domains)

    def test_layout_contract(self):
        self.assertEqual(tuple(self.bank), design.KEYS)
        np.testing.assert_array_equal(self.bank["H9"], np.argwhere(MASK))
        np.testing.assert_array_equal(design.read(self.x, self.bank["H9"]), self.x[:,:,MASK])
        for sites in self.bank.values():
            self.assertEqual(sites.shape, (15, 2))
            self.assertTrue(np.all(np.diff(sites @ [20, 1]) > 0))
            self.assertTrue(design.MASK_OUT[tuple(sites.T)].all())
            self.assertEqual(design.read(self.x, sites).shape, (32, 5, 15))

    def test_mask_and_replay(self):
        x = self.x.copy()
        x[:,:,5:15,5:15] = np.nan
        y = np.full_like(self.y, np.nan)
        y[:,:,3:7,3:7] = self.y[:,:,3:7,3:7]
        replay = design.layouts(x, y.reshape(-1,2,100), self.domains)
        for key in self.bank:
            np.testing.assert_array_equal(self.bank[key], replay[key])

    def test_read_and_limited_diagnostics(self):
        sites = self.bank["Target"]
        readings = design.read(self.x,sites)
        mask = np.full_like(self.x,np.nan)
        mask[:,:,sites[:,0],sites[:,1]] = readings
        for arr in [mask, self.x]:
            result = design.diagnose({"Target":sites}, arr[:24], self.y[:24], arr[24:],
                                     self.y[24:], self.domains[:24], self.domains[24:])
            if arr is mask:
                masked = result
            else:
                self.assertEqual(masked, result)
        self.assertEqual(len(result), 2)
        self.assertEqual(sum(r["count"] for r in result),8)

    def test_reject_bad_sites(self):
        for bad in ([9,9], [-1,3], [20,2], self.bank["H9"][0]):
            sites = self.bank["H9"].copy()
            sites[-1] = bad
            with self.assertRaises(ValueError):
                design.read(self.x,sites)
        for sites in [self.bank["H9"][:14], self.bank["H9"].astype(float)]:
            with self.assertRaises(ValueError):
                design.read(self.x,sites)

    def test_schur_matches_direct_refit(self):
        rng = np.random.default_rng(42)
        p = 5*len(design.SITES)
        x, y = rng.normal(size=(31,p)), rng.normal(size=(31,16))
        v, w = rng.normal(size=(19,p)), rng.normal(size=(19,16))
        gram = x.T @ x / len(x) + design.RIDGE * np.eye(p)
        train = gram, x.T @ y / len(x)
        held = v.T @ v / len(v), v.T @ w / len(v)

        def mse(seq):
            if not seq:
                return (w*w).mean()
            sites = (np.asarray(seq)[:,None]*5 + np.arange(5)).ravel()
            weights = np.linalg.solve(gram[sites][:,sites], train[1][sites])
            return np.mean((w-v[:,sites]@weights)**2)

        for chosen in ([], [13,58,172,64]):
            scores = design._candidate_gain(train, held, chosen)
            for i in [21, 98, 242, 299]:
                self.assertAlmostEqual(scores[i], mse(chosen)-mse(chosen+[i]), places=10)

    def test_targeted_signal_selects_sites(self):
        # Four source corners jointly determine the future increment.
        # Their sum commutes with rotation and reflection.
        x = self.x.copy()
        delta = x[:,-1,::19,::19].sum((1,2))
        y = np.zeros_like(self.y)
        y[:,1] = delta[:,None,None]
        z, s = design._normalize(x[:,:,design.MASK_OUT])
        d = design._center(y, len(y)) / s[:,None]
        ids = design._target(z,d,self.domains,129)
        corners = {(0,0),(0,19),(19,0),(19,19)}
        self.assertTrue(corners.issubset(map(tuple,design.SITES[ids])))


if __name__ == "__main__":
    unittest.main()
