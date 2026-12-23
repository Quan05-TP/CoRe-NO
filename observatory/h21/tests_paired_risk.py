import unittest
import numpy as np
from . import paired_risk as Q,panels as P

class Risk(unittest.TestCase):
    def test_weights(self):
        g=np.random.default_rng(1247)
        w=g.random((14,8,30))
        a=Q.weights(g,100,8)
        b=Q.weights(g,100,30)
        z=Q.resample(w,a,b)
        for r in range(100):
            check=np.mean(np.repeat(np.repeat(w,(8*a[r]).round().astype(int),axis=1),
                                   (30*b[r]).round().astype(int),axis=2),axis=(1,2))
            np.testing.assert_allclose(z[r],check)
    def test_competitor(self):
        g={k:np.arange(16).reshape(8,2)for k in P.NAMES}
        errors=np.zeros((3,8,16))
        errors[0]=1.
        errors[1]=2.
        errors[2]=1.5
        names=["new","A","B"]
        r=Q.compare(errors,names,g,("A","B"),500)["stats"]
        self.assertTrue(r["passes"])
        self.assertAlmostEqual(r["macro"]["estimate"],100./3)
        for k in P.NAMES:
            self.assertEqual(r[k]["rival"],"B")
            self.assertEqual(r[k]["wins"],8)
        errors[1,2]=.9
        r=Q.compare(errors,names,g,("A","B"),500)["stats"]
        self.assertFalse(r["passes"])
        self.assertEqual(r["Forced"]["wins"],7)
        # Each candidate has a uniform average risk but different lucky
        # strata. The panel minimum must be reselected on every draw.
        errors[1,:,:8]=.1
        errors[1,:,8:]=2.3
        errors[2,:,:8]=2.3
        errors[2,:,8:]=.1
        r=Q.compare(errors,names,g,("A","B"),500)["stats"]
        self.assertLess(r["Forced"]["fixed"][0],0.)
        self.assertAlmostEqual(r["Forced"]["fixed"][1],100./6)
        self.assertFalse(r["passes"])
