import unittest
import numpy as np
from . import resolvable as V, score_response as K


class EvidenceTests(unittest.TestCase):
    def test_projection(self):
        r = np.random.default_rng(461)
        a = r.normal(size=(5,3,19,91))
        b = r.uniform(.1,1.,(5,1))
        q,p,u,w,g = V.contraction(a,b)
        z = a[...,75:]
        np.testing.assert_allclose(q+p,V.adj(z)@z)
        self.assertLess(np.linalg.eigvalsh(g).max(),1.)
        self.assertGreaterEqual(np.linalg.eigvalsh(g).min(),-1.e-10)
        a[...,:75] = 0.
        q,p,u,w,g = V.contraction(a,b)
        np.testing.assert_allclose(g,0.,atol=1.e-10)

    def test_crossratio(self):
        r = np.random.default_rng(749)
        h = r.normal(size=(11,2,160))
        w = np.full((11,2),.5)
        p,m = V.phasebank(h,h,w)
        for j in (0,1,2,3,4,5,8,9,10,11,12,13):
            np.testing.assert_allclose(p[...,j],0.,atol=1.e-12)

    def test_alignment(self):
        r = np.random.default_rng(46)
        v = r.normal(size=(3,4,23,20,20))
        t = K.R.D.INJECT+np.array(K.Q.LAGS)
        j = v[0]
        d = (j[:,t+2,8:12,8:12]-j[:,t+1,8:12,8:12])
        y = d.reshape(2,2,2,16).transpose(2,0,1,3)
        m = K.B.MODES[1]
        x,z = K.Q.test_data(v,m)
        np.testing.assert_array_equal(z[:8],y.reshape(-1,16))
        a,b,c = K.Q.S.grid(m)[:3]
        for k,off in enumerate(t):
            np.testing.assert_array_equal(x[k*4:k*4+4],j[:,off+c,a,b])

    def test_effect(self):
        y = np.zeros((27,2,2,2,16))
        y[:,:,0,1] = 2.
        y[:,:,1,0] = -1.
        h = K.split(y)
        np.testing.assert_equal(h[...,0,:],2.)
        np.testing.assert_equal(h[...,1,:],1.)
        np.testing.assert_equal(h[...,2,:],1.5)
        np.testing.assert_equal(h[...,3,:],1.)
        z = K.statistics(y,y[None])
        for k in ("ordinary","pooled","response"):
            np.testing.assert_equal(z[k],0.)

    def test_relative_skill(self):
        q = np.ones((len(K.ARMS),8,256))
        q[K.PRIMARY] = .25
        rows = K.resample([q]*5,128)
        for row in rows:
            want = dict(joint=125.,rms=50.).get(row["metric"],75.)
            self.assertEqual(row["wins"],8)
            self.assertAlmostEqual(row["gain"],want)
