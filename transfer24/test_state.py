import unittest
import numpy as np
from . import path_state as S, evidence as E


class CrossTests(unittest.TestCase):
    def test_block_elimination(self):
        rng = np.random.default_rng(702)
        for d in (1,4):
            v = rng.normal(size=(4,9,5,8,d))
            if d==1:
                v = v+1j*rng.normal(size=v.shape)
            w = rng.uniform(size=(4,9))
            w /= w.sum(1,keepdims=True)
            h,z = S.conditional(w,v)
            self.assertTrue(np.all((z[:,0]>=0)&(z[:,0]<=1.)))
            for i in range(4):
                a = np.concatenate([v[i,:,0],v[i,:,2]],-1).reshape(-1,2*d)
                c = np.concatenate([v[i,:,3],v[i,:,4]],-1).reshape(-1,2*d)
                g = w[i].repeat(8)/8.
                signal = (np.sum((abs(a)**2)*g[:,None])+.5*np.sum((abs(c)**2)*g[:,None]))/(3.*d)
                k = (a.conj().T*g)@a + (.12*signal+S.EPS)*np.eye(d*2)
                rd = np.linalg.solve(k,(a.conj().T*g)@c)
                s = (w[i,:,None,None]*a.reshape(9,8,2*d)).sum(0)@rd
                z = s.reshape(8,2,d).swapaxes(0,1)
                np.testing.assert_allclose(h[2][i]+h[3][i],z,atol=1.e-10)

    def test_masks(self):
        u = S.split()
        self.assertEqual(len(u),3584)
        self.assertEqual(int(u.sum()),1792)
        start = 0
        for count in (96,128):
            q = u[start:start+count*16].reshape(4,-1,4,4)
            self.assertTrue(np.all(q==q[:1,:,:1,:1]))
            start += count*16

    def test_one_history(self):
        r = np.random.default_rng(4411)
        n,k = 8,6
        w = r.random((n,k))
        w /= w.sum(1,keepdims=True)
        x = r.normal(size=(n,75))
        y = r.normal(size=(n,16))
        q = r.normal(size=(n,k,160))
        p = S.L.Packet(x,q,w,np.zeros((n,k)),{"Anchor":y},x,y[...,None])
        for arm in E.ARMS:
            f = E.features(p,y,arm)
            j = E.features(p.take([4]),y[[4]],arm)
            np.testing.assert_allclose(f[[4]],j,atol=1.e-8)
        self.assertTrue(np.all(np.isfinite(f)))
