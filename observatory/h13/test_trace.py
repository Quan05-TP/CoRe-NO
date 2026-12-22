"""No benchmark files are used by these tests."""
import unittest

import numpy as np

from observatory import inputs
from . import menu, trace, legacy


class ScalarTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(2347).normal(size=(7, 9, 3, 20, 20))

    def test_replay_original_on_every_short_scalar_layout(self):
        for k, (_, span, channel) in enumerate(menu.ACTIONS):
            if channel != 0 or span != 0:
                continue
            plan = menu.PLANS[k]
            obs = menu.select(self.x, plan)
            xy = np.unique(plan[:, 2:4], axis=0)
            # Same float32 storage as H12's normalized input grid.
            z = obs.astype("f4")
            raw = np.zeros((len(z), 5, 20, 20), dtype="f4")
            raw[:, :, xy[:, 0], xy[:, 1]] = self.x[:, -5:, 0, xy[:, 0], xy[:, 1]]
            with inputs.layout(xy):
                fields = inputs.bank.predict(raw)[0]
            np.testing.assert_allclose(trace.predict(z, k), menu.movement(fields),
                                       rtol=2.e-9, atol=1.e-11)

    def test_original_units_after_normalization(self):
        rng = np.random.default_rng(881)
        x = rng.normal(size=(22, 9, 3, 20, 20))
        y = rng.normal(size=(15, 2, 100))
        xy = np.unique(menu.PLANS[0, :, 2:4], axis=0)
        ref = legacy.run(x[:10], y[:10], x[10:15], y[10:], self.x, xy)["Trace"]
        read = menu.select(self.x, menu.PLANS[0])
        z, scale = menu.normalize(read, np.zeros(len(read), dtype=int))
        np.testing.assert_allclose(trace.predict(z, 0)*scale, ref, atol=1.e-6, rtol=1.e-5)

    def test_mixed_layout_drops_only_velocity(self):
        baseline = None
        for k, (_, _, channel) in enumerate(menu.ACTIONS):
            if channel == 0:
                continue
            z = menu.select(self.x, menu.PLANS[k])
            z[:, 50:] = np.nan
            answer = trace.predict(z, k)
            if baseline is None:
                baseline = answer
            np.testing.assert_array_equal(answer, baseline)
            self.assertEqual(answer.shape, (len(z), 16))
        self.assertGreater(np.linalg.norm(baseline), 0.)

    def test_extended_times_and_probe_boundary(self):
        for k in [0, 1, 4]:
            ids, sites = trace._sites(k)
            _, _, _, probe, cut, left, right = trace._prepare(sites)
            t = menu.PLANS[k, ids, 0]
            self.assertTrue(np.all(t[:cut] < 7))
            self.assertTrue(np.all(t[cut:] >= 7))
            self.assertEqual(probe.shape[1:], (cut, len(t) - cut))
            self.assertEqual(len(left), 60 if k == 0 else 40)
            np.testing.assert_array_equal(t[right] - t[left], 1)
        z = menu.select(self.x, menu.PLANS[4])
        before = trace.predict(z, 4)
        z[:, 50:55] *= -1
        self.assertGreater(np.linalg.norm(trace.predict(z, 4) - before), 1.e-8)
        np.testing.assert_array_equal(trace.predict(np.ones_like(z), 4), 0.)
        np.testing.assert_allclose(trace.predict(z + 9., 4), trace.predict(z, 4), atol=1.e-11)

    def test_invalid_input(self):
        z = np.zeros((3, 75))
        for k in (-1, 48, 1., True):
            with self.assertRaises(ValueError):
                trace.predict(z, k)
        with self.assertRaises(ValueError):
            trace.predict(z[:, :50], 0)
        z[0, 0] = np.nan
        with self.assertRaises(ValueError):
            trace.predict(z, 1)


if __name__ == "__main__":
    unittest.main()
