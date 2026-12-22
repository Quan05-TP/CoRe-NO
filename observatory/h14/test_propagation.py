"""No archives required. Synthetic samples are independent of the task data."""
import unittest

import numpy as np

from . import menu, propagation as prop


class Propagation(unittest.TestCase):
    def test_equivariance_independence_and_station_offsets(self):
        rng = np.random.default_rng(81)
        ids = np.array([0, 11, 23, 31, 4, 49, 53, 11, 49])
        x = rng.normal(size=(len(ids), 75))
        offsets = np.column_stack((np.tile(rng.normal(size=(len(ids), 10)), (1, 5)),
                                   np.tile(rng.normal(size=(len(ids), 5)), (1, 5))))
        p, f = prop.predict(x, ids)
        self.assertEqual(p.shape, (len(ids), 16, 6))
        self.assertEqual(f.shape, (len(ids), 20))
        pi, fi = prop.predict((offsets-x)[::-1], ids[::-1])
        np.testing.assert_allclose(pi[::-1], -p, atol=1.e-10)
        np.testing.assert_allclose(fi[::-1], f, atol=1.e-8)
        ps, fs = prop.predict(x[1:2], ids[1:2])
        np.testing.assert_allclose(ps, p[1:2], atol=1.e-10)
        np.testing.assert_allclose(fs, f[1:2], atol=1.e-8)
        self.assertFalse(prop.predict(offsets, ids)[0].any())
        np.testing.assert_allclose(f[:, 8:12].sum(1), 1.)
        self.assertTrue(np.all((f[:, 16:18] >= 0) & (f[:, 16:18] <= 1)))

    def test_forward_and_spatial_masking(self):
        rng = np.random.default_rng(332)
        for k in (-1, 19, 53):
            plan = menu.FIRST if k < 0 else menu.PLANS[k]
            left, right, _, _, temporal, spatial = prop._maps(k)
            self.assertTrue((plan[right[temporal[0]], 0] <= 6).all())
            sensors = plan[right, 1], plan[right, 0]-plan[left, 0]
            x = rng.normal(size=(7, len(plan)))
            for j, fit in enumerate(spatial):
                hold = (plan[:, 0] > 6) | (plan[:, 2:] == menu.PILOT[j]).all(1)
                self.assertFalse(hold[right[fit[0]]].any())
                self.assertFalse(hold[left[fit[0]]].any())
                # Even if the caller normalized each field using all readings,
                # pseudo-forecasting in the original units must be causal.
                def forward(z):
                    if k == -1:
                        sd = z.std(1, keepdims=True)
                        u = (z-z.mean(1, keepdims=True))/sd
                    else:
                        u, sd = menu.normalize(z, np.full(len(z), k))
                    a, b = prop._conditional(u[:, right]-u[:, left], fit, sensors)
                    return a[..., 0]*sd, b
                z = x.copy()
                z[:, hold] += rng.normal(size=(len(z), hold.sum()))*30.
                np.testing.assert_allclose(forward(z), forward(x), atol=1.e-10)

    def test_temporal_speed_and_pilot(self):
        # Independently sampled plane waves on two speed scales.
        rng = np.random.default_rng(215)
        t, _, r, c = menu.FIRST.T
        angle = rng.uniform(0, 2*np.pi, (64, 1, 32))
        radius = np.abs(rng.normal(size=angle.shape))/.8
        pos = r[:, None]*np.sin(angle) + c[:, None]*np.cos(angle)
        phase = rng.uniform(0, 2*np.pi, angle.shape)
        def synth(speed):
            x = np.cos((pos-speed*t[:, None])*radius+phase).mean(2)
            return prop.predict(x)[1].mean(0)
        slow, fast = synth(.16), synth(.64)
        self.assertGreater(fast[4], slow[4]+.15)
        self.assertGreater(slow[8], .75)
        self.assertGreater(slow[14], .3)

    def test_center_sign_on_retarded_samples(self):
        # A well-specified kernel is a unit check for sign and time ordering.
        # This is not evidence of performance on an unknown physical system.
        k = 51
        grams, obs, dest = prop._geometry()
        key = prop.SPECS.index((0, .12, .87, 0, 0))
        sites = np.r_[obs[k], dest]
        gram = grams[key][np.ix_(sites, sites)]
        rng = np.random.default_rng(342)
        y = rng.normal(size=(768, len(sites))) @ np.linalg.cholesky(
            gram + 1.e-8*np.eye(len(sites))).T
        p, _ = prop.predict(y[:, :75], np.full(len(y), k))
        truth = y[:, -16:]-y[:, -32:-16]
        self.assertLess(np.mean((p[:, :, 0]-truth)**2), np.mean(truth**2))

    def test_reject_bad_shapes(self):
        self.assertEqual(prop.predict(np.empty((0, 50)))[0].shape, (0, 16, 6))
        for x, ids in [(np.ones((1, 75)), None), (np.ones((1, 50)), [1]),
                       (np.ones((1, 75)), [54]), (np.ones((1, 75)), [-1]),
                       (np.ones((1, 75)), [.1]), (np.full((1, 50), np.nan), None)]:
            with self.assertRaises(ValueError):
                prop.predict(x, ids)
