import unittest
import numpy as np
from . import two_sided as H


class ContrastTests(unittest.TestCase):
    def test_gradient_and_singleton(self):
        r = np.random.default_rng(310)
        x = r.normal(size=(20,75))
        y = r.normal(size=(20,160))
        p = r.normal(size=(20,203))
        w = r.normal(size=p.shape)
        a = H.parameters(x,y)
        s = r.uniform(.2,1.,(20,1))
        for arm in H.ARMS:
            with self.subTest(arm=arm):
                def get(h):
                    return H.objective(h,y,x,s,arm,a)
                v,g,m = get(p)
                d = (get(p+w*1.e-5)[0]-get(p-w*1.e-5)[0])/2.e-5
                np.testing.assert_allclose(d,(g*w).sum(),rtol=1.e-4,atol=1.e-5)
                np.testing.assert_allclose(H.decode(p[:1],s[:1],arm,a),m[:1])

    def test_splits(self):
        ids = [j for x in H.D.SPLITS.values() for j in range(*x)]
        a = [H.D.config(j)[0] for j in ids]
        self.assertEqual(len(ids),len(set(a)))
        self.assertEqual(max(H.D.CUTS)+2,H.D.FRAMES-1)
        for i in (0,1,7,1921):
            _,(nx,nz,sub),origin = H.D.config(i)
            _,q,s = H.D.I.bump(nx,nz,np.random.default_rng(i))
            np.testing.assert_allclose(np.linalg.norm(q[0]),np.linalg.norm(q[1]),rtol=1.e-5)

    def test_pair_read(self):
        v = np.random.default_rng(645).uniform(.1,.9,(12,4,H.D.FRAMES,20,20))
        v[:,:,:12] = v[:,0:1,:12]
        for mode in H.B.MODES:
            x,y = H.identity(v,mode)
            np.testing.assert_allclose(y-H.effect(y),(y-H.effect(y))[np.arange(len(x))^1])
            i,j,t = H.S.grid(mode)[:3]
            self.assertTrue(np.all((i<5)|(i>=15)|(j<5)|(j>=15)))
            self.assertLessEqual(t.max(),0)
            for n in range(len(x)):
                case,step = divmod(n,8)
                lag,k = divmod(step,4)
                start = H.D.INJECT+H.LAGS[lag]
                np.testing.assert_array_equal(x[n],v[case,k,start+t,i,j])
                target = v[case,k,start+2]-v[case,k,start+1]
                np.testing.assert_array_equal(y[n,H.C],target[8:12,8:12].ravel())
