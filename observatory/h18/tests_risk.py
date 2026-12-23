import unittest
import torch
from . import risk as R

class RiskTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1327)
        torch.set_num_threads(1)
    def test_chords(self):
        a=torch.randn(42,16,dtype=torch.double)
        y=torch.randn(42,16,dtype=torch.double)
        slope,band=R.normalized(a,y)
        self.assertLess(float(slope.diff().max()),1.e-7)
        self.assertLess(float(band.diff().max()),1.e-7)
        ret=R.integrate(slope)*R.rms(a)
        exact=R.rms(y)-R.rms(a[:,None]*a.new_tensor(R.KNOTS)[None,:,None]-y[:,None]).squeeze(-1)
        torch.testing.assert_close(ret,exact)
        r=R.concave(torch.randn(5,4,8))
        self.assertTrue((r.diff()<=0).all())
        self.assertTrue((R.integrate(r)[:,:,1]==0).all())

    def test_actions(self):
        a=torch.randn(128,16)
        y=torch.randn_like(a)
        f=torch.randn(128,16,34)
        model=R.train(a,f,y,113,steps=8,batch=32)
        out=R.assess(model,a,f,torch.ones(128,1))
        self.assertEqual(out["utility"].shape,(128,21))
        self.assertTrue((out["utility"][:,0]==0).all())
        self.assertTrue((out["soft"]>=0).all()and(out["soft"]<=2).all())
        self.assertTrue((R.designs()[out["utility"].argmax(1)]==out["decision"]).all())
