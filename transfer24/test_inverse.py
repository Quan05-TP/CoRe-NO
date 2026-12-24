import unittest
import numpy as np
from . import pulse as P, inverse as I, groups as G
from . import hypotheses as H, sets as S, varying as V


class Trial(unittest.TestCase):
    def test_adjoint(self):
        for mode,n,m,cut in (("Twelve",40,6,18),("Thermal1Now",20,4,13)):
            self.assertLess(P.check(mode,n,m,cut)[:,2].max(),1.e-6)
            rng = np.random.default_rng(414)
            u,c = rng.normal(size=(n,n)),rng.uniform(.5,1.,size=(n,n))
            g = I.green(n,c,m,cut,mode)
            y = P.march(u,c,m,cut,P.plan(mode),False)[0]
            np.testing.assert_allclose(g@u.ravel(),y,atol=1.e-10)

    def test_lift(self):
        rng = np.random.default_rng(317)
        for layer in (True,False):
            n = 40
            items = 4
            p = np.r_[V.sources(rng,n,layer)[:2].reshape(-1),.06,rng.uniform(
                -.2,.2,size=I.speed_basis(n,layer).shape[1])]
            a = rng.normal(size=(n,n))
            b = rng.normal(size=(n,n))
            u,v,fn = I.latent(p,.671,layer,2,n,True)
            for _ in range(items):
                t = rng.normal(size=p.shape)
                def f(d):
                    z,c,_ = I.latent(p+t*d,.671,layer,2,n,True)
                    return np.sum(a*z)+np.sum(b*c)
                h = .000001
                np.testing.assert_allclose((f(h)-f(-h))/(2*h), t@fn(a,b),atol=1.e-6)

    def test_source_groups(self):
        for key in S.KEYS:
            a = np.concatenate([S.index(i,key)for i in S.SLICES])
            np.testing.assert_array_equal(np.sort(a),np.arange(512 if key=="plate" else 128))

    def test_retrieval(self):
        rng = np.random.default_rng(765)
        records = dict(fit=rng.normal(size=(13,6,24)),prior=rng.normal(size=(13,2)),
                       linear=rng.normal(size=(13,2,16)))
        s,r,f,y = H.retrieve(records)
        self.assertTrue(((r>=0)&(r<=1)).all())
        for i in range(13):
            v = H.retrieve({k:t[i:i+1] for k,t in records.items()})[0]
            np.testing.assert_allclose(v,s[i:i+1],atol=1.e-12)
        s0,r0,f0,y0 = H.retrieve(records,cap=1)
        np.testing.assert_array_equal(records["fit"][:,0,8:],f0)

    def test_one_query(self):
        rng = np.random.default_rng(311)
        x = rng.normal(size=(4,75))
        with self.assertRaises(ValueError):
            H.candidates(x[:,:74],"Twelve",x[:,:2])
        b = {"a":rng.normal(size=(200,91)),"b":rng.normal(size=(100,91))}
        a = H.prior(x,b)
        np.testing.assert_allclose(a[0],H.prior(x[:1],b)[0],atol=1.e-12)


if __name__=="__main__":
    unittest.main()
