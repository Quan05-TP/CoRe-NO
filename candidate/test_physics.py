import unittest

import numpy as np

from candidate import physics
from evolve import panel


class PhysicsTests(unittest.TestCase):
    def test_isolation(self):
        x = np.random.default_rng(129).normal(size=(5,5,20,20))
        expected = physics.predict(x)
        self.assertEqual(tuple(expected), physics.ARMS)
        x[:,:,~panel.MASK] = np.nan
        x[2:] = 5.
        obtained = physics.predict(x)
        shifted = physics.predict(-3*x+2)
        for a,y in expected.items():
            self.assertEqual(y.shape,(5,2,100))
            np.testing.assert_allclose(obtained[a][:2],y[:2],atol=1.e-10)
            np.testing.assert_allclose(obtained[a][2:],5.,atol=1.e-10)
            np.testing.assert_allclose(shifted[a],-3*obtained[a]+2,atol=1.e-8)
        x[0,:,panel.MASK] = np.nan
        with self.assertRaises(ValueError):
            physics.predict(x)

    def test_posterior(self):
        params = physics._maps(tuple(np.argwhere(panel.MASK).ravel()))
        m, p, det = params
        self.assertEqual(m.shape,(72,75,200))
        np.testing.assert_allclose(m.sum(1),1.,atol=1.e-7)
        self.assertTrue(np.isfinite(det).all())
        self.assertGreater(np.linalg.eigvalsh(p).min(),-1.e-8)
        z = np.random.default_rng(11).normal(size=(4,75))
        v,w = physics._mix(z,params)
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue((w>=0).all())
        np.testing.assert_allclose(w.sum(1),1.)


if __name__ == "__main__":
    unittest.main()
