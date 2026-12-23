"""Column, budget and conditional-variance controls for repeated forecasts."""
import numpy as np
import unittest
from . import repeat_freeze as f,repeat_score as a


class Decision(unittest.TestCase):
    def test_groups(self):
        rng=np.random.default_rng(32450)
        y=rng.normal(size=(3,64,24*f.m.LEADS))
        p=rng.normal(size=y.shape)
        h=p*0.
        # Short synthetic panel with the physical Fourier count in the scorer.
        y=np.tile(y,(1,1,9))[:,:,:f.m.b.Q]
        p=np.tile(p,(1,1,9))[:,:,:f.m.b.Q]
        h=np.tile(h,(1,1,9))[:,:,:f.m.b.Q]
        offset=rng.normal(size=(3,1,f.m.b.Q))
        d=a.risk(p,y,h)
        z=a.risk(p+offset,y,h)
        np.testing.assert_allclose(d["contrast"],z["contrast"])
        self.assertLess(np.mean(d["single"]),np.mean(z["single"]))
        v=a.spread(y)
        for i,u in enumerate(y):
            pair=sum(((u-r)**2).mean()for r in u)/len(u)*.5
            self.assertAlmostEqual(pair,(v[i]**2).mean())

    def test_no_cheating(self):
        m=f.m
        rng=np.random.default_rng(20657)
        s=rng.normal(size=(2,m.N))
        i=rng.permutation(m.b.D)[:75]
        n=16
        bank={"Conditional_Auto_plan":i,"Conditional_Auto_16_map":rng.normal(size=(n,m.b.Q)),
              "x":rng.normal(size=(m.STEPS,m.N)),"y":rng.normal(size=(m.LEADS,m.N))}
        x=rng.normal(size=(2,m.g.E.B,m.b.D))
        def deploy():return a.forecast(s,lambda k:x[:,:,k],bank,f.MAIN,n)
        p=deploy()
        x[:,:,np.setdiff1d(np.arange(m.b.D),i[:n])]+=1.
        x[0,5,i[:n]]+=7.
        q=deploy()
        np.testing.assert_array_equal(q[1],p[1])
        np.testing.assert_array_equal(q[0,:5],p[0,:5])
        np.testing.assert_array_equal(q[0,6:],p[0,6:])
        self.assertGreater(np.linalg.norm(q[0,5]-p[0,5]),1.)
