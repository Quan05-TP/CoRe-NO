import unittest
import numpy as np
from . import bank as B,orient as O

class Axes(unittest.TestCase):
    def test_orthogonal(self):
        for m in B.MODES:
            plan=B.geometry(m)[0]
            p=O.coordinates(plan)
            for i in range(3):
                np.testing.assert_allclose(p[i]@p[i],p[i],atol=1.e-13)
                np.testing.assert_allclose(p[i]@p[i-1],0.,atol=1.e-13)
            np.testing.assert_allclose(p.sum(0),np.eye(75)-1./75.,atol=1.e-13)
            a=plan[:,2]
            b=plan[:,:2].sum(1)
            np.testing.assert_allclose(p[-1]@a,0.,atol=1.e-13)
            np.testing.assert_allclose(p[1]@b,0.,atol=1.e-13)
            np.testing.assert_allclose(p[0]@b,b-b.mean(),atol=1.e-13)

    def test_scaling_and_response_parity(self):
        rng=np.random.default_rng(519601)
        for m in B.MODES:
            plan=B.geometry(m)[0]
            x=rng.normal(size=(16,75))
            banks=[O.operators(rng.normal(size=(448,91)),plan)for i in range(3)]
            a=O.score(banks,x,plan)
            b=O.score(banks,3.*x+7.,plan)
            c=O.score(banks,-x,plan)
            for key in a:
                np.testing.assert_allclose(a[key]*3.,b[key],atol=1.e-11)
            np.testing.assert_allclose(a["full"],a["odd"]+a["even"],atol=1.e-13)
            np.testing.assert_allclose(a["reverse_all"],c["full"],atol=1.e-13)
            np.testing.assert_allclose(2.*a["no_trend"],a["reverse_trend"]+a["full"],atol=1.e-13)
            np.testing.assert_allclose(a["odd"],-c["odd"],atol=1.e-13)
            np.testing.assert_allclose(a["even"],c["even"],atol=1.e-13)

    def test_value_is_not_direction(self):
        rng=np.random.default_rng(205637)
        plan=B.geometry(B.MODES[0])[0]
        x=rng.normal(size=(8,75))
        z,s,p,w,d,e,b=O.measured(x,plan)
        z1=z-2*p[:,1]
        np.testing.assert_allclose(B.rms(z1),B.rms(z),atol=1.e-12)
        np.testing.assert_allclose(B.rms(z1@O.coordinates(plan)[1]),w[:,1])
        np.testing.assert_allclose(B.rms(z1@O.coordinates(plan)[2]),w[:,2])
        np.testing.assert_allclose(z1@O.coordinates(plan)[1],-p[:,1],atol=1.e-12)
        # Do not conflate a fixed-feature response with a refit. The
        # raw pilot can change under an actual input slope intervention.
        self.assertGreater(abs(B.rms(z1[:,:8]-z1[:,8:16])-d).max(),.001)

if __name__=="__main__":unittest.main()
