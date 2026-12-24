import unittest
import numpy as np
from . import quartets as H


class QuartetTests(unittest.TestCase):
    def test_gradient_and_singleton(self):
        r = np.random.default_rng(310)
        x = r.normal(size=(20,75))
        y = r.normal(size=(20,160))
        p = r.normal(size=(20,203))
        w = r.normal(size=p.shape)
        a = H.P.power(y),H.Q.parameters(x,y)
        s = r.uniform(.2,1.,(20,1))
        for arm in H.ARMS:
            with self.subTest(arm=arm):
                def get(h):
                    return H.objective(h,y,x,s,arm,a,H.factors(H.scale(y),arm))
                v,g,m = get(p)
                d = (get(p+w*1.e-5)[0]-get(p-w*1.e-5)[0])/2.e-5
                np.testing.assert_allclose(d,(g*w).sum(),rtol=1.e-4,atol=1.e-5)
                np.testing.assert_allclose(H.P.decode(p[:1],s[:1],arm,a),m[:1])


    def test_group(self):
        v = np.random.default_rng(812).normal(size=(120,160))
        p = H.group(v)
        np.testing.assert_allclose(H.transpose(p),v,atol=1.e-12)
        np.testing.assert_allclose((p*p).sum(),(v*v).sum())
        # Reversing both signs should not change either common or width-only.
        u = H.group(v[np.arange(len(v))^1])
        np.testing.assert_allclose(u,p*np.array([1.,-1.,1.,-1.])[None,:,None])
        w = H.group(v[np.arange(len(v))^2])
        np.testing.assert_allclose(w,p*np.array([1.,1.,-1.,-1.])[None,:,None])

    def test_schedule(self):
        v = H.generate(np.random.default_rng(342),96,32)
        for i in (0,2,3,4,5):
            np.testing.assert_array_equal(v[::2,i],v[1::2,i])
        np.testing.assert_array_equal(v[:,1],np.arange(len(v))%2)
