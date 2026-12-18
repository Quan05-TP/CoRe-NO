"""Five-frame controls on synthetic trajectories only."""
import json
import unittest

import numpy as np

from . import controls as c


def _demo():
    rng = np.random.default_rng(37)
    mask = np.zeros((20,20),bool)
    mask[[3,16],2:18:3] = True
    mask[7:13:2,3] = True
    z = rng.normal(size=(37,5,15)).astype("f4")
    z -= z[:,-1].mean(1)[:,None,None]
    x = np.zeros((37,5,20,20),"f4")
    x[:,:,mask] = z
    y = rng.normal(size=(31,2,100)).astype("f4")
    return x[:24],y[:24],x[24:31],y[24:],x[31:],mask


class TestControls(unittest.TestCase):
    def test_budget_selection_and_mask(self):
        x,y,vx,vy,q,m = _demo()
        p,meta = c.predict(x,y,vx,vy,q,m)
        json.dumps(meta,allow_nan=False)
        self.assertEqual(set(p),set(c.ARMS))
        self.assertEqual(set(meta),set(p))
        mix = np.array(meta["AKR"]["mixing"])
        self.assertEqual(mix.shape,(12,5))
        self.assertTrue((mix>=0).all())
        self.assertAlmostEqual(float(mix.sum()),1.)
        for arm,info in meta.items():
            self.assertEqual(len(info["trials"]),1 if arm in c.ARMS[:3] else 8)
            self.assertEqual(info["choice"]["val"],min(info["validation"]))
            self.assertGreaterEqual(info["seconds"],0.)
            self.assertEqual(p[arm].dtype,np.float32)
            self.assertEqual(p[arm].shape,(len(q),2,100))
            self.assertTrue(np.isfinite(p[arm]).all())
        np.testing.assert_array_equal(p["Mean"],0.)
        np.testing.assert_allclose(p["HistoryMean"][:,0,0],q[:,:,m].mean((1,2)),atol=1.e-6)
        for a in (x,vx,q):
            a[:,:,~m] = np.nan
        q[1:] = 0.
        other,stats = c.predict(x,y,vx,vy,q[:2],m.ravel())
        for arm in p:
            self.assertEqual(stats[arm]["choice"],meta[arm]["choice"])
            np.testing.assert_allclose(p[arm][0],other[arm][0],atol=1.e-6)

    def test_spatial_recovery(self):
        x,_,vx,_,q,m = _demo()
        ids = c._sites(m)
        h = c._harmonic(ids)
        np.testing.assert_allclose(h.sum(0),1.,atol=1.e-12)
        def target(a):
            return np.repeat(c._pack(a,ids)[:,-1:]@h,2,axis=1)
        p,meta = c.predict(x,target(x),vx,target(vx),q,m)
        for arm in ("Harmonic","Ridge","KRR","AKR"):
            np.testing.assert_allclose(p[arm],target(q),atol=1.e-6)
            if arm!="Harmonic":
                self.assertTrue(meta[arm]["choice"]["residual"])

    def test_dmd_recovers_linear_dynamics(self):
        # Each trajectory has a separate spatial pattern and the same decay.
        rng = np.random.default_rng(521)
        x = rng.normal(size=(42,1,15))*.8**np.arange(5)[None,:,None]
        h = rng.normal(size=(15,100))
        truth = x[:,0:1]@h*.8**np.array([5,6])[None,:,None]
        for delay in (1,3):
            model = c._dmd(x[:36],truth[:36],h,delay,1.e-8,"harmonic")
            np.testing.assert_allclose(model(x[36:]),truth[36:],atol=1.e-6)

    def test_degenerate_observations_and_invalid_mask(self):
        x,y,vx,vy,q,m = _demo()
        p,_ = c.predict(x*0,y*0,vx*0,vy*0,q*0,m)
        for v in p.values():
            np.testing.assert_array_equal(v,0.)
        x[:,:,m] = np.nan
        with self.assertRaisesRegex(ValueError,"non-finite"):
            c.predict(x,y,vx,vy,q,m)
        bad = m.copy()
        bad[3,2],bad[5,5] = False,True
        with self.assertRaisesRegex(ValueError,"interior"):
            c.predict(x,y,vx,vy,q,bad)


if __name__ == "__main__":
    unittest.main()
