import unittest
import numpy as np
from . import last_reading as L,geometry,interval as I


class LastSensor(unittest.TestCase):
    def test_same_law(self):
        rng=np.random.default_rng(4705)
        a=rng.normal(size=(6,15))
        h=rng.normal(size=15)
        m=rng.normal(size=(9,15))
        x=np.zeros((4,6))
        e=L.ellipse(a,h,m,x)
        # At the center of a single ellipse the posterior radius is
        # largest. Check it independently against the 7-row null space.
        r=L.worst([e])
        ref=[np.linalg.norm(h@I.coordinates(np.vstack((a,t)))[1]) for t in m]
        np.testing.assert_allclose(r,np.repeat([ref],4,0),rtol=1.e-9)
        test=L.worst([e],.1)
        self.assertTrue((test+1.e-11>=r).all())
        np.testing.assert_allclose(L.worst([e],1.e5),L.maxrange([e]))

    def test_two_laws(self):
        a=lambda *values:tuple(np.array([[t]],dtype=float) for t in values)
        # Upper arm and lower arm both move in the same direction.
        # Equal measured values remove that direction completely.
        e=a(0.,1.,0.,.6,.8)
        f=a(0.,1.,-1.,.6,.8)
        self.assertAlmostEqual(L.pair(e,f).item(),2.6,places=9)
        self.assertAlmostEqual(L.pair(e,f,.25).item(),1.+.30+1.60*np.sqrt(1.-.25**2),places=8)
        g=a(2.3,1.,0.,.3,.4)
        self.assertTrue(np.isneginf(L.pair(e,g)[0,0]))
        self.assertTrue(np.isfinite(L.pair(e,g,.16)[0,0]))

    def test_against_grid(self):
        rng=np.random.default_rng(321127)
        def draw():
            c,s,m,a,b=rng.normal(size=(5,5,7))
            return c,abs(s)+.1,m,a,abs(b)
        e,f=draw(),draw()
        for delta in (.0,.125,.6):
            got=L.pair(e,f,delta)
            for i,j in np.ndindex(got.shape):
                c,s,m,a,b=[v[i,j]for v in e]
                d,t,n,u,v=[k[i,j]for k in f]
                lo=max(c-s,d-t-2*delta)
                hi=min(c+s,d+t+2*delta)
                if hi<lo:
                    self.assertTrue(np.isneginf(got[i,j]))
                    continue
                obs=np.linspace(lo,hi,16001)
                x=np.clip((obs-c)/s,-1.,1.)
                y0=-u/np.hypot(u,v)
                y=np.clip(np.clip(y0,(obs-2*delta-d)/t,(obs+2*delta-d)/t),-1.,1.)
                span=m-n+a*x-u*y+b*np.sqrt(1-x*x)+v*np.sqrt(1-y*y)
                self.assertGreaterEqual(got[i,j]+1.e-7,span.max())
                self.assertLess(got[i,j]-span.max(),.00065)

    def test_choices(self):
        for name,p in geometry.PLACES.items():
            for k in ((0,1,2),(0,2)):
                menu=L.options(name,k)
                np.testing.assert_array_equal(menu[0,:3],p[-1])
                self.assertEqual(len(set(map(tuple,menu))),len(menu))
                self.assertFalse({(*r,0)for r in p[:-1]}&set(map(tuple,menu)))
                self.assertTrue((menu[:,2]<=0).all())
