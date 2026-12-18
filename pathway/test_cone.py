"""Checks for the analytic propagation control without any data archives."""
import unittest

import numpy as np

from evolve import panel
from subspace import physical
from . import cone


class ConeTests(unittest.TestCase):
    def test_invariances(self):
        q = np.random.default_rng(457).normal(size=(4,5,20,20))
        ref = cone.predict(q)
        self.assertEqual(tuple(ref), cone.ARMS)
        midpoint = physical.predict(q)["SpectralProbe"].mean(1)
        q[:, :, ~panel.MASK] = np.nan
        q[2:] = -1.25
        got = cone.predict(q)
        scaled = cone.predict(q*3+2.)
        for a in cone.ARMS:
            self.assertEqual(got[a].shape, (4,2,100))
            self.assertEqual(got[a].dtype, np.float64)
            np.testing.assert_allclose(ref[a].mean(1), midpoint, atol=1.e-8)
            np.testing.assert_allclose(ref[a][:2], got[a][:2], atol=1.e-8)
            np.testing.assert_allclose(got[a][2:], -1.25, atol=1.e-8)
            np.testing.assert_allclose(scaled[a], 3*got[a]+2., atol=1.e-7)
        q[0,0,panel.MASK] = np.inf
        with self.assertRaises(ValueError):
            cone.predict(q)
        with self.assertRaises(ValueError):
            cone.predict(q[:, :4])

    def test_hypothesis_and_distance_masks(self):
        z = np.random.default_rng(467).normal(size=(3,75))
        w = np.eye(72)[[0,32,48]]
        original = np.ones((3,100))
        full, short, long = cone._motion(z,w,original)
        local = cone._geometry()[0]
        self.assertTrue(np.any(local==1.))
        for a in (full,short,long):
            np.testing.assert_allclose(a[0],1.)
        np.testing.assert_allclose(short[1:],np.tile(local,(2,1)))
        np.testing.assert_allclose(full[:,local==1.], 1.)
        np.testing.assert_allclose(full-short,(1.-local)*(long-original),atol=1.e-12)
        self.assertGreater(np.std(full[1:,local<.01]),1.e-5)


if __name__=="__main__":
    unittest.main()
