import unittest
import numpy as np
from . import paired_field as H


class FieldTests(unittest.TestCase):
    def test_gradient_and_singleton(self):
        r = np.random.default_rng(310)
        x = r.normal(size=(20,75))
        y = r.normal(size=(20,160))
        p = r.normal(size=(20,203))
        w = r.normal(size=p.shape)
        a = H.power(y),H.Q.parameters(x,y)
        s = r.uniform(.2,1.,(20,1))
        for arm in H.ARMS:
            with self.subTest(arm=arm):
                def get(h):
                    return H.objective(h,y,x,s,arm,a)
                v,g,m = get(p)
                d = (get(p+w*1.e-5)[0]-get(p-w*1.e-5)[0])/2.e-5
                np.testing.assert_allclose(d,(g*w).sum(),rtol=1.e-4,atol=1.e-5)
                np.testing.assert_allclose(H.decode(p[:1],s[:1],arm,a),m[:1])

    def test_spatial_partition(self):
        r = np.random.default_rng(7465)
        for block in [(5,16),(9,4,16)]:
            x = r.normal(size=block)
            v = H.modal(x)
            np.testing.assert_allclose(v.sum(-2),x,atol=1.e-12)
            np.testing.assert_allclose((v*v).sum((-2,-1)),(x*x).sum(-1))

    def test_effect_difference(self):
        r = np.random.default_rng(732)
        p,y = r.normal(size=(2,20,160))
        u = np.ones((4,4))
        v,g = H.local(p,y,u)
        a = r.normal(size=(10,160)).repeat(2,axis=0)
        np.testing.assert_allclose(H.local(p+a,y,u)[0],v)
        np.testing.assert_allclose(g[::2],-g[1::2])
        np.testing.assert_allclose(H.local(y,y,u)[0],0.)
