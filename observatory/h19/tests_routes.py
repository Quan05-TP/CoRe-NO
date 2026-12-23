import unittest
import numpy as np
from . import routes as R

class RouteChecks(unittest.TestCase):
    def test_speed_and_measurement(self):
        m=R.maps()
        for k,t in m:
            self.assertFalse(m[k,t][64:192,64:192].any())
        fluid=np.full((256,256),3.)
        p=R.min_time(fluid,m)
        self.assertTrue((p["FourHybrid"][102:154,102:154]<1).all())
        self.assertTrue((p["Thermal1Now"][102:154,102:154]>2).all())
        q=R.regional(p["Thermal1Now"],fluid,np.ones((4,4)),2)
        self.assertEqual(q[6],16)
        slow=R.min_time(fluid*1.e4,m)
        self.assertTrue((slow["FourHybrid"][102:154,102:154]>2).all())
        for k in p:self.assertTrue((slow[k]>=p[k]-1.e-8).all())

    def test_axis(self):
        m=np.zeros((256,256),bool)
        m[102,52]=True
        q=R.min_time(np.full((256,256),3.),{("FourHybrid",-4):m})
        self.assertAlmostEqual(q["FourHybrid"][102,102],50*R.UNIT*np.sqrt(3)/2.-4.)
