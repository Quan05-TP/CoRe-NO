import unittest
import numpy as np
from . import recover as U

class Recovery(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(U.auc([.8,.8,.15],[1,0,0]),.75)
        self.assertEqual(U.auc([.4],[1]),"")
        self.assertEqual(U.auc([0.,1.],[1,0]),0.)

    def test_ties(self):
        a=np.ones((4,16))
        a[1]=0.
        y=np.array([1.,1.,.5,0.])[:,None]*np.ones((1,16))
        cal=np.array([[1,1,1,1,1,1],[0,0,0,0,1,0],[0,0,0,0,1,0],[0,-1,1,0,0,0]],float)
        q,g,b=U.policy(y,a,cal)
        self.assertEqual(q["tie"],.5)
        self.assertEqual(q["actual"],.25)
        self.assertEqual(q["ece"],0.)
        self.assertEqual(q["panel_gap"],0.)
        self.assertEqual(g["positive"]["success"],1.)
        self.assertEqual(g["raw"]["gain"],0.)
        self.assertAlmostEqual(g["scaled"]["gain"],40.)
        self.assertEqual(len(b),2)

    def test_radial(self):
        g=np.random.default_rng(21)
        y=g.normal(size=(10,16))
        y[2]=0.
        h=g.normal(size=(10,13,16))
        r=np.broadcast_to(np.geomspace(.00001,12.,13),(10,13))
        c=np.zeros_like(r)
        rec,b=U.at_radius(y,h,c,r)
        self.assertTrue(rec["fraction"]==1.)
        self.assertTrue(rec["remainder"]>=0.)
        self.assertAlmostEqual(rec["discount"],rec["realized_first"]+rec["remainder"],places=10)
        for z in b:
            self.assertTrue(z["minimal"]<=z["actual"]<=z["maximal"])
        rec,b=U.at_radius(y,np.zeros_like(h),np.ones_like(c),r)
        self.assertEqual(rec["fraction"],0.)
        self.assertEqual(rec["success"],"")


class Direction(unittest.TestCase):
    def test_axis(self):
        from . import direction as D
        a=np.array([[1.,-1.],[1.,-1.],[1.,-1.],[1.,-1.]])
        b=np.array([[1.,-1.],[-1.,1.],[1.,1.],[0.,0.]])
        d=D.diagnose(a,b)
        self.assertAlmostEqual(d["opportunity"],25.)
        self.assertAlmostEqual(d["signed_axis"],50.)
        self.assertAlmostEqual(d["mse"],d["direction_mse"]+d["magnitude_mse"])
        self.assertAlmostEqual(d["wrong_way"],.50)
        self.assertAlmostEqual(d["abstain"],.25)
        self.assertAlmostEqual(d["slope"],0.)
        z=D.diagnose(2*a,.25*a)
        self.assertAlmostEqual(z["slope"],8.)
        self.assertAlmostEqual(z["scaled"],100.)

    def test_rescale(self):
        from . import direction as D
        g=np.random.default_rng(21)
        y=g.normal(size=(50,16))
        z=D.diagnose(y,y+.45*g.normal(size=y.shape))
        self.assertGreater(z["scaled"],z["actual"])
        self.assertGreater(z["opportunity"],z["scaled"])
        self.assertGreater(z["slope"],0.)
        self.assertLess(z["slope"],1.)
