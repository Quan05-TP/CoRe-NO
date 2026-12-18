"""Synthetic tests of kernel baselines, selection and query isolation."""
import json
import unittest

import numpy as np

from . import kernel as k, panel


def _demo(layout):
    rng = np.random.default_rng(4721)
    fields = rng.normal(size=(45,3,20,20))
    x = panel.encode(fields,layout)[0]
    y = rng.normal(size=(37,100))
    return x[:29],y[:29],x[29:37],y[29:],x[37:]


class KernelTests(unittest.TestCase):
    def test_ridge_matches_explicit_primal_and_press(self):
        rng = np.random.default_rng(83)
        x,y,q = rng.normal(size=(24,9)),rng.normal(size=(24,4)),rng.normal(size=(5,9))
        model = k._Spectrum(x,"linear")
        reg = .09
        factor = ((x-x.mean(0))**2).sum()/len(x)
        def predict(a,b,z):
            u = a-a.mean(0)
            beta = np.linalg.solve(u.T@u+factor*reg*np.eye(a.shape[1]),u.T@(b-b.mean(0)))
            return (z-a.mean(0))@beta+b.mean(0)
        np.testing.assert_allclose(model.predict(model.query(q),model.project(y),reg),
                                   predict(x,y,q),atol=1.e-12)
        loo = model.loo(model.project(y),reg,y)
        for i in range(len(x)):
            keep = np.arange(len(x))!=i
            np.testing.assert_allclose(loo[i],predict(x[keep],y[keep],x[i]),atol=1.e-11)

    def test_selection_and_held_out_measurements(self):
        for layout in panel.LAYOUTS:
            x,y,vx,vy,q = _demo(layout)
            pred,stats = k.predict(layout,x,y,vx,vy,q)
            json.dumps(stats,allow_nan=False)
            self.assertEqual(set(pred),{"AKR","KRR","Ridge"})
            for arm,m in stats.items():
                self.assertEqual(len(m["validation"]),8)
                self.assertEqual(m["val"],min(m["validation"]))
                self.assertEqual(sum(t["residual"] for t in m["trials"]),4)
                self.assertEqual(pred[arm].shape,(len(q),100))
                self.assertTrue(np.isfinite(pred[arm]).all())
            mix = np.array(stats["AKR"]["mixing"])
            self.assertEqual(mix.shape,(12,5))
            self.assertAlmostEqual(mix.sum(),1.)
            self.assertTrue((mix>=0).all())
            for z in (x,vx,q):
                z[:,:,~panel.mask(layout)] = np.nan
            q[1:] = 0.
            changed,meta = k.predict(layout,x,y,vx,vy,q[:2])
            for arm in pred:
                self.assertEqual(stats[arm]["choice"],meta[arm]["choice"])
                np.testing.assert_allclose(changed[arm][0],pred[arm][0],atol=1.e-6)

    def test_harmonic_recovery_and_velocity_control(self):
        layout = "three"
        x,_,vx,_,q = _demo(layout)
        h = lambda z:k._pack(layout,z)[:,-1]@panel.harmonic(layout)
        pred,stats = k.predict(layout,x,h(x),vx,h(vx),q)
        for arm in stats:
            self.assertTrue(stats[arm]["choice"]["residual"])
            np.testing.assert_allclose(pred[arm],h(q),atol=1.e-6)
        pred,stats = k.predict(layout,x,h(x),vx,h(vx),q,False)
        for info in stats.values():
            self.assertEqual(len(info["trials"]),8)
            self.assertFalse(any(p["residual"] for p in info["trials"]))

    def test_constant_target_and_finite_guard(self):
        x,y,vx,vy,q = _demo("small")
        pred,_ = k.predict("small",x*0,y*0+2,vx*0,vy*0+2,q*0,False)
        for p in pred.values():
            np.testing.assert_allclose(p,2.)
        x[0,0,panel.mask("small")] = np.nan
        with self.assertRaisesRegex(ValueError,"observations"):
            k.predict("small",x,y,vx,vy,q)
