"""Checks for the synthetic H10 placement experiment."""
import unittest

import numpy as np

from . import conditional as c


class ConditionalTest(unittest.TestCase):
    def setUp(self):
        self.ring = np.argwhere(c.MASK)
        self.shifted = self.ring.copy()
        self.shifted[0] = [4,5]

    def test_minimax(self):
        for family in ("wave","advection","diffusion"):
            result = c.pair_bound(self.ring, family)
            self.assertTrue(result["indistinguishable"])
            self.assertGreater(result["minimax_rmse"],0.)
            self.assertEqual(result["rank"], 1)
            restored = c.pair_bound(self.shifted, family)
            self.assertFalse(restored["indistinguishable"])
            self.assertEqual(restored["minimax_rmse"],0.)
            self.assertEqual(restored["rank"], 2)
        self.assertAlmostEqual(c.pair_bound(self.ring)["minimax_rmse"],.6218671481916375,places=12)

    def test_identifiable(self):
        source = c.signals("source",22398)
        est = c.fit(*c.observe(source,self.ring,0.))
        self.assertEqual(len(est["encoder"]), 10)
        for family in c.FAMILIES:
            query, y = c.observe(c.signals(family,c.SEEDS[0]),self.ring,0.)
            result = c.forecast(est,query)
            self.assertEqual(tuple(result), c.MODELS)
            for key in ("Modal","StableModal"):
                np.testing.assert_allclose(result[key], y[:,6]-y[:,5], atol=1e-10, rtol=0.)
                np.testing.assert_allclose(result[key][:1], c.forecast(est,query[:1])[key], atol=1e-10)
            with self.assertRaises(ValueError):
                c.forecast(est,query[:,:,:14])

    def test_common_noise_and_target(self):
        generator = c.signals("wave",c.SEEDS[0],True)
        orig,y = c.observe(generator,self.ring,.05)
        moved,z = c.observe(generator,self.shifted,.05)
        clean,_ = c.observe(generator,self.ring,0.)
        np.testing.assert_allclose(orig[:,:,1:],moved[:,:,1:])
        np.testing.assert_array_equal(y,z)
        self.assertGreater(np.linalg.norm(orig-clean),1.)
        self.assertGreater(np.linalg.norm(orig[:,:,0]-moved[:,:,0]),1.)

    def test_shift_and_noise_can_break_recovery(self):
        source = c.signals("source",22398)
        est = c.fit(*c.observe(source,self.ring,0.))
        for shifted,noise in [(True,0.),(False,.05)]:
            q,y = c.observe(c.signals("advection",c.SEEDS[1],shifted),self.ring,noise)
            d = y[:,6]-y[:,5]
            pred = c.forecast(est,q)["Modal"]
            self.assertGreater(np.linalg.norm(q-q@est["span"]),1.)
            self.assertGreater(np.linalg.norm(d-pred),1.)

    def test_selection_in_resampling(self):
        # Each resample concentrates on one of the two rows. A different
        # reference wins on each. A fixed winner would overstate the upper bound.
        bank = {}
        for fold in c.DOMAINS:
            for name in c.KEYS:
                e = {"Target":[1.,1.],"H9":[.5,2.],"Random":[2.,.5]}.get(name,[3.,3.])
                bank[fold,name] = dict(Modal=np.array(e),StableModal=np.array(e),
                                       Hold=np.array([4.,4.]))
        weights = np.array([[2,0],[0,2]])
        rows = list(c.compare_target(bank,weights,"wave",True,.0))
        self.assertEqual(len(rows), 18)
        self.assertAlmostEqual(rows[0]["gain_pct"],20.)
        self.assertEqual(rows[0]["lo95"],-100.)
        self.assertEqual(rows[0]["hi95"],-100.)


if __name__ == "__main__":
    unittest.main()
