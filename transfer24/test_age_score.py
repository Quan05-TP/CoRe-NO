"""Numerical checks that do not access any intervention archive."""
import unittest
import numpy as np
from . import age_score as S


class Score(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(512)
        self.y=rng.normal(size=(32*16,16))
        self.q=rng.normal(size=(32*16,len(S.NAMES),16))

    def test_compare(self):
        v=S.moments(self.y,self.q)
        self.assertEqual(v.shape,(32,2,2,len(S.NAMES),3,3))
        a,b,c=S.stats(v.sum((0,1,2)))
        for j in range(len(S.NAMES)):
            np.testing.assert_allclose(a[j],S.F.scores(self.y,self.q[:,j]),atol=1.e-10)
        np.testing.assert_allclose(a[:,1:],(200*b*c-100*b*b)[:,1:],atol=1.e-10)

    def test_groups(self):
        y=self.y.reshape(32,2,2,4,16)
        p=self.q.reshape(32,2,2,4,len(S.NAMES),16)
        v=S.moments(self.y,self.q)
        s=S.summarize(v[:,:,:,None],dict())
        r=[a for a in s if a["method"]=="Learn"and a["age"]=="3"and a["grid"]=="120x80"]
        point=S.F.scores(y[:,1,0].reshape(-1,16),p[:,1,0,:,S.PRIMARY].reshape(-1,16))
        np.testing.assert_allclose(point,[a["skill"]for a in r])

    def test_cluster(self):
        w=S.resample(512,90,np.random.default_rng(102))
        np.testing.assert_array_equal(w.reshape(90,-1,16).sum(1),np.full((90,16),32))
        v=S.moments(self.y,self.q).sum((1,2))
        z=np.repeat(v[:,None,:S.MATCH,1],8,axis=1)
        z[:,:,S.PRIMARY,1:]=z[:,:,S.PRIMARY,:1]
        a=S.bootstrap(z,151)
        self.assertEqual(a.shape,(151,S.MATCH))
        np.testing.assert_allclose(a[:,S.PRIMARY],100.)
        means=S.stats(np.repeat(z.sum(0)[:,:,None,:],3,axis=2))[0][:,:,1]
        s,r=S.compare(means,a)
        self.assertTrue(s["stable"])
        self.assertEqual(len(r),11)
        self.assertEqual(s["wins"],8)
        x=np.zeros_like(means)
        self.assertFalse(S.compare(x,np.zeros_like(a))[0]["stable"])


if __name__=="__main__":
    unittest.main()
