"""Small synthetic checks, independent from any held-out trajectories."""
import unittest
import numpy as np
from . import dispersion, panel, assess


class TestModes(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(32).normal(size=(6,5,20,20))

    def test_positive(self):
        maps,prec,det=dispersion._maps()
        np.testing.assert_allclose(maps.sum(1),1.,atol=1.e-10)
        np.testing.assert_allclose(prec.sum(1),0.,atol=1.e-10)
        self.assertTrue(np.isfinite(det).all())
        self.assertGreater(np.linalg.eigvalsh(prec).min(),-1.e-10)

    def test_inductive(self):
        x=self.x.copy()
        y,p=dispersion.predict(x)
        x[:,:,~panel.MASK]=np.nan
        x[1:] *= 100
        z,r=dispersion.predict(x)
        np.testing.assert_allclose(y[0],z[0],atol=1.e-10)
        np.testing.assert_allclose(p[0],r[0],atol=1.e-10)
        np.testing.assert_allclose(p.sum(1),1.,atol=1.e-10)
        np.testing.assert_allclose(dispersion.predict(x[:1]*2.+8.)[0],2*y[:1]+8.,atol=1.e-10)

    def test_order(self):
        self.assertEqual(panel.MASK.sum(),15)
        self.assertFalse(panel.MASK[5:15,5:15].any())
        y,_=assess.physics(self.x)
        self.assertEqual(set(y),set(assess.PHYS))
        self.assertTrue(np.array_equal(y["Freeze"][:,0],y["Freeze"][:,1]))
        self.assertFalse(np.allclose(y["Shrink"],y["ShrinkReverse"]))
        z,_=assess.physics(self.x[:,[3,2,1,0,4]])
        np.testing.assert_allclose(y["Shrink"],z["ShrinkReverse"],atol=1.e-10)


if __name__=="__main__":
    unittest.main()
