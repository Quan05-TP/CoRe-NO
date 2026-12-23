import unittest
import numpy as np
from . import decisions as D,curvature as C,offset

class Tests(unittest.TestCase):
    def setUp(self):
        self.g=np.random.default_rng(85412)
        self.n=44
        self.y=self.g.normal(size=(self.n,16))
        self.t=self.g.normal(size=(self.n,16))
    def test_identity(self):
        for a in (self.t,self.y,self.y*0.,self.y*.000002):
            vals=C.bounds(C.labels(self.y,C.actions(a)))
            score,pol=D.check_actions(self.y,a,vals)
            for r in score:
                self.assertAlmostEqual(r["mu"],r["predicted"],places=8)
                self.assertAlmostEqual(r["below"],0.,places=8)
                self.assertAlmostEqual(r["above"],0.,places=8)
            for r in pol:self.assertGreaterEqual(r["gain"],-.0001)
    def test_partial(self):
        a=self.g.normal(size=(self.n,2,500))
        b=self.g.normal(size=(self.n,500))
        head=self.g.normal(size=(self.n,2,12))
        moment=self.g.normal(size=(self.n,2,10))
        v=D.pair_assay(a,b,b,head,moment)
        self.assertEqual(44,len(v))
        for u in v:
            self.assertAlmostEqual(u["actual"],1.,places=7)
            self.assertAlmostEqual(u["zero_mse"],1.,places=7)
        v=D.pair_assay(a,a[:,0],b,head,moment)
        for u in v[:22]:self.assertAlmostEqual(u["actual"],0.,places=7)
    def test_level(self):
        a=self.t
        p=offset.summary(self.y,a)
        q=offset.summary(self.y,-a)
        self.assertAlmostEqual(p["mean_sq"]+p["detail_sq"],p["full_sq"])
        self.assertAlmostEqual(p["level_abs"],q["level_abs"])
        self.assertAlmostEqual(p["detail_cosine"],-q["detail_cosine"])
    def test_force(self):
        raw=self.t
        f=np.zeros((self.n,24))
        f[:,:16]=raw
        f[:,16]=f[:,21]=abs(raw.mean(1))
        f[:,17]=f[:,22]=raw.std(1)
        f[:,23]=1.
        r=D.options(self.y,raw,f)
        self.assertAlmostEqual(r["revised"],0.)
        self.assertAlmostEqual(r["versus_raw"],0.)
