import unittest
import numpy as np

from chronos import panel, transport


class TransportTest(unittest.TestCase):
    def test_blind(self):
        rng = np.random.default_rng(14)
        for layout in panel.LAYOUTS:
            x = rng.normal(size=(8,3,20,20))
            fields,mu,s = panel.encode(x,layout)
            x[:,:,5:15,5:15] = np.nan
            altered,m1,s1 = panel.encode(3*x-4,layout)
            np.testing.assert_allclose(altered,fields,atol=1.e-6)
            np.testing.assert_allclose(m1,3*mu-4)
            np.testing.assert_allclose(s1,3*s)
            bank,r,v,p,folds = transport._bank(layout)
            np.testing.assert_allclose(bank.sum(1),1,atol=1.e-12)
            np.testing.assert_allclose(r.sum(1),1,atol=1.e-12)
            for train,col,prec in folds:
                omitted = np.setdiff1d(np.arange(len(p[0])),train)
                self.assertFalse(r[:,omitted][:,:,col].any())
                np.testing.assert_allclose(prec.sum(1),0,atol=1.e-12)

    def test_inductive(self):
        rng = np.random.default_rng(17)
        y = rng.normal(size=(36,100))
        for layout in panel.LAYOUTS:
            z = panel.encode(rng.normal(size=(38,3,20,20)),layout)[0]
            a = [z[:24],y[:24],z[24:36],y[24:36]]
            pred,meta = transport.predict(layout,*a,z[36:])
            z[37] *= 101
            check,_ = transport.predict(layout,*a,z[36:])
            self.assertEqual(len(meta["Transfer"]["trials"]),8)
            self.assertEqual(len(meta["Transfer"]["choice"]["folds"]),2)
            for arm in pred:
                np.testing.assert_allclose(check[arm][0],pred[arm][0],atol=1.e-7)

    def test_unit_change(self):
        rng = np.random.default_rng(35)
        z = panel.encode(rng.normal(size=(38,3,20,20)),"three")[0]
        y = rng.normal(size=(36,100))
        pred,meta = transport.predict("three",z[:24],y[:24],z[24:36],y[24:36],z[36:],False)
        for arm in pred:
            self.assertTrue(np.isfinite(pred[arm]).all())
            self.assertGreater(np.linalg.norm(pred[arm]),1.e-5)
        self.assertEqual(len(meta["Transfer"]["choice"]["folds"]),1)


if __name__=="__main__":
    unittest.main()
