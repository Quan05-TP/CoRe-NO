"""Synthetic tests independent of the reused development objects."""
import unittest

from . import hx_transport as h
from .test_geometry_response import synthetic
from .hxldc_center import panel,reference
from .hx_transport import np


def data(layout='full'):
    rng = np.random.default_rng(595)
    _,z = synthetic('gap')
    q = np.concatenate([rng.uniform([.04,.1],[.24,.9],(30,2)),
                        rng.uniform([.76,.1],[.96,.9],(30,2))])
    x = rng.uniform(size=(16,36,4))
    x[:,:,3] = x[:,:1,3]+1.
    val = x[:,0,3,None]
    u = q[:,1]-.5
    v = 1.-q[:,0]
    w = 1.+q[:,0]
    y = np.stack([(3.-u*u-v*v-w*w)*val**2,val*u,val*v,val*w],axis=2)
    return reference(dict(panel(x,q),y=y),596,layout),z


class Transport(unittest.TestCase):
    def test_solenoidal_residual_and_parity(self):
        rng = np.random.default_rng(2)
        a = rng.normal(size=(10,2))
        b = rng.normal(size=(8,2))
        def v(pts):
            return h.solenoidal(a,pts,.5)@np.arange(20.)
        y = v(b)
        np.testing.assert_allclose(v(b*[1.,-1.]),y*np.repeat([1.,-1.],8),atol=1.e-10)
        eps = 1.e-5
        dx = v(b+[eps,0])-v(b-[eps,0])
        dy = v(b+[0,eps])-v(b-[0,eps])
        np.testing.assert_allclose((dx[:8]+dy[8:])/(2*eps),0.,atol=1.e-6)

    def test_ridge_reproduces_dual(self):
        for layout in ('full','complement'):
            s,z = data(layout)
            for mode in ('fixed','selected','linear'):
                q,f,mu,laws = h.ridge_fields(s,z,mode)
                pred,_ = h.op.spatial_fit(s,q,f,mu,laws,z['q'][0].astype(float))
                ref,_ = h.evaluate(s,z,'dual_'+mode)
                np.testing.assert_allclose(pred,ref,atol=1.e-6,rtol=1.e-6)

    def test_target_safety_and_mask(self):
        s,z = data()
        with self.assertRaises(ValueError):
            h.predict(s,dict(z,y=1))
        with self.assertRaises(ValueError):
            h.predict(s,dict(z,sy=np.ones((len(z['x']),1,1))))
        with self.assertRaises(ValueError):
            h.predict({k:v[:15] for k,v in s.items()},z)
        fixed = h.panel(s,19,'random_fixed')
        self.assertEqual(fixed['q'].shape,(16,30,2))
        np.testing.assert_allclose(fixed['w'].sum(1),1.)
        self.assertTrue((fixed['q'][0]==fixed['q']).all())

    def test_no_dependence_on_other_targets(self):
        s,z = data()
        whole,diag = h.evaluate(s,z)
        self.assertEqual(diag['status'],'ok')
        single = h.predict(s,{k:v[:1] for k,v in z.items()})
        np.testing.assert_allclose(single,whole[:1],atol=1.e-6)
        for m in h.ARMS:
            pred,_ = h.evaluate(s,z,m)
            self.assertTrue(np.isfinite(pred).all())
        perm = np.arange(len(s['y']))[::-1]
        np.testing.assert_allclose(h.predict({k:v[perm] for k,v in s.items()},z),
                                   whole,atol=1.e-6)

    def test_no_gap_fallback(self):
        s,_ = data()
        _,z = synthetic('smooth')
        pred,diag = h.evaluate(s,z)
        self.assertEqual(diag['status'],'no_gap')
        np.testing.assert_allclose(pred,h.op.predict(s,z))

    def test_pairing(self):
        x = np.random.default_rng(77).uniform(size=(1,3,7,5))
        stats = list(h.compare(np.concatenate((x,2.*x))))
        self.assertEqual(len(stats),5)
        for row in stats:
            self.assertEqual((row['panel_wins'],row['object_wins']),(3,7))
            for k in ('gain_pct','lo','hi'):
                self.assertAlmostEqual(row[k],50.)


if __name__=='__main__':
    unittest.main()
