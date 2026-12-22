"""Synthetic fixed-layout checks. No query responses or data files."""
import unittest
import numpy as np

from . import regression as reg


class RegressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261222)
        self.x, self.v, self.q = [rng.normal(size=(n, 75)) for n in (32, 16, 22)]
        beta = rng.normal(size=(75, 16))
        self.y, self.w = self.x @ beta, self.v @ beta

    def test_multiphysics_order(self):
        x = np.arange(75.)[None]
        full, pilot, added, changes, recent = reg._features(x)
        np.testing.assert_array_equal(full, x)
        np.testing.assert_array_equal(pilot, x[:, :50])
        np.testing.assert_array_equal(added, x[:, 50:])
        d = np.array([10]*10+[5]*5)
        np.testing.assert_array_equal(changes[0], np.tile(d, 4))
        np.testing.assert_array_equal(recent[0], np.r_[40:50, 70:75, d, np.zeros(15)])
        basis, filt = reg._spatial()
        np.testing.assert_allclose(basis.T @ basis, np.eye(16), atol=1.e-12)
        self.assertTrue(((filt >= 0) & (filt <= 1)).all())

    def test_ridge_matches_primal(self):
        # Independent solve in feature coordinates with a free intercept.
        a, b = self.x.mean(0), self.y.mean(0)
        x = self.x-a
        scale = (x*x).sum(1).mean()
        candidates = []
        for penalty in (1.e-4, .001, .01, .03, .1, .3, 1., 10.):
            beta = np.linalg.solve(x.T @ x+penalty*scale*np.eye(75), x.T @ (self.y-b))
            estimate = b+(self.v-a) @ beta
            rms = np.sqrt(np.mean((estimate-self.w)**2, axis=1))
            loss = np.mean(rms/(np.sqrt(np.mean(self.w**2, axis=1))+.03))
            candidates.append((loss, b+(self.q-a) @ beta))
        result = reg.fit_predict(self.x, self.y, self.v, self.w, self.q)
        np.testing.assert_allclose(result["Ridge"], min(candidates, key=lambda p:p[0])[1],
                                   atol=1.e-9)
        self.assertEqual(list(result), ["Ridge", "KRR", "AKR"])

    def test_query_isolation(self):
        data = self.x, self.y, self.v, self.w
        result = reg.fit_predict(*data, self.q)
        subset = reg.fit_predict(*data, self.q[:3][::-1])
        for name in result:
            self.assertEqual(result[name].shape, (22, 16))
            np.testing.assert_allclose(result[name][:3][::-1], subset[name], atol=1.e-9)

    def test_singular(self):
        x, y = np.zeros((3, 75)), np.zeros((3, 16))
        for pred in reg.fit_predict(x, y, x, y, self.q[:1]).values():
            np.testing.assert_array_equal(pred, np.zeros((1, 16)))
        self.assertAlmostEqual(reg._risk(np.ones_like(y), y), 1/.03)

    def test_akr_uses_added_signal(self):
        # The only predictive direction is a temporal trajectory in the
        # extra block. High-variance pilot fluctuations mask that signal.
        rng = np.random.default_rng(16)
        a = rng.normal(size=(112, 75))*100.
        response = rng.normal(size=(len(a), 1))
        a[:, 50:] = response * np.arange(1., 26.)/25.
        target = np.tile(response, (1, 16))
        pred = reg.fit_predict(a[:32], target[:32], a[32:48], target[32:48], a[48:])
        self.assertLess(reg._risk(pred["AKR"], target[48:]), .02)
        self.assertGreater(reg._risk(pred["Ridge"], target[48:]), .2)

    def test_reject(self):
        args = [self.x, self.y, self.v, self.w, self.q]
        for i, bad in enumerate([self.x[:, :-1], self.y[:1], self.v[:0], self.w[:, :2],
                                 self.q*np.nan]):
            with self.assertRaises(ValueError):
                reg.fit_predict(*(args[:i]+[bad]+args[i+1:]))


if __name__ == "__main__":
    unittest.main()
