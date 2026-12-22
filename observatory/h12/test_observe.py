"""Synthetic tests for the post-seal station diagnostics."""
import unittest

import numpy as np

from observatory.h11 import policy as old
from . import observe, policy, prepare


class ObserveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2584)
        n = 21
        cls.x = rng.normal(size=(n, 5, 20, 20))*np.geomspace(1.e-4, 23., n)[:, None, None, None]
        cls.x[0] = cls.x[0, :1]
        cls.x[1] = 2.
        cls.x += rng.normal(size=(n, 1, 1, 1))
        cls.y = rng.normal(size=(n, 2, 100))
        cls.p = policy.Policy(np.array([4, 3, 2, 1, 2, 3, .1, 1]))
        cls.q = cls.build(cls.x)

    @classmethod
    def build(cls, x):
        batches = []
        for arm in prepare.ARMS:
            raw, k = cls.p.acquire(x, arm)
            z, mu, sd = prepare.normalize(raw)
            batches.append(dict(z=z, mu=mu, sd=sd, layout=k))
        q = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        return dict(q, first=cls.p.first, layouts=cls.p.layouts)

    def test_readers_and_scores(self):
        n = len(self.y)
        out, weight, ids = observe._predict(self.q, n)
        np.testing.assert_allclose(weight.sum(1), 1.)
        first = self.x[:, :, self.p.first[:, 0], self.p.first[:, 1]]
        check = old._prediction(first, self.p._pilot)
        np.testing.assert_allclose(out["Pilot"][0], check, rtol=1.e-4, atol=2.e-6)
        scores = self.p.scores(first)
        scores[:, self.p.fixed] -= policy.SWITCH
        for arm in policy.ARMS:
            raw, k = self.p.acquire(self.x, arm)
            np.testing.assert_array_equal(ids[arm], k)
            pred, sign, affine, gain = out[arm]
            np.testing.assert_allclose(gain, scores[np.arange(n), k], atol=1.e-7)
            np.testing.assert_array_equal(affine[:2], out["Pilot"][1][:2])
            self.assertLessEqual(np.max(np.abs(sign)), 1.+1.e-12)
            for j in np.unique(k):
                check = old._prediction(raw[k == j], policy._bank()[-2][j])
                np.testing.assert_allclose(pred[k == j], check, rtol=1.e-4, atol=3.e-6)

    def test_metrics(self):
        rows = observe.diagnose(self.q, self.y, "demo")
        self.assertEqual([a["policy"] for a in rows], ["Pilot", *prepare.ARMS])
        fixed = next(a for a in rows if a["policy"] == "Fixed")
        self.assertEqual(fixed["changed_fixed_pct"], 0.)
        self.assertEqual(fixed["changed_geometry_pct"], 100.)
        self.assertEqual(fixed["layout_6"], len(self.y))
        for r in rows:
            self.assertEqual(list(r), list(rows[0]))
            self.assertAlmostEqual(r["sign_gain"], rows[0]["sign_mse"]-r["sign_mse"])
            self.assertAlmostEqual(r["skill_gain_pp"], r["skill"]-rows[0]["skill"])
            if r["policy"] != "Pilot":
                self.assertEqual(r["readings"], 75)
                self.assertAlmostEqual(r["skill_vs_fixed_pp"], r["skill"]-fixed["skill"])
                self.assertEqual(sum(r[f"layout_{k}"] for k in range(8)), len(self.y))
        self.assertEqual(rows[0]["readings"], 50)
        self.assertEqual(rows[0]["affine_gain"], 0.)
        pred = observe._predict(self.q, len(self.y))[0]["Fixed"][0]
        y = np.zeros_like(self.y)
        y[:, 1].reshape(-1, 10, 10)[:, 3:7, 3:7] = pred.reshape(-1, 4, 4)
        matched = observe.diagnose(self.q, y, "demo")[1+policy.ARMS.index("Fixed")]
        self.assertEqual(matched["center"], 0.)
        self.assertEqual(matched["skill"], 100.)
        self.assertEqual(matched["amplitude"], 1.)

    def test_isolation(self):
        # Perturb only Active's extra readings. No other arm may respond.
        q = dict(self.q, z=self.q["z"].copy())
        n = len(self.y)
        for i, k in enumerate(q["layout"][:n]):
            xy = self.p.extra[k, 0]
            col = np.nonzero((self.p.layouts[k] == xy).all(1))[0][0]
            q["z"][i, 0, col] += 10.
        before = observe.diagnose(self.q, self.y, "demo")
        after = observe.diagnose(q, self.y, "demo")
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[2:], after[2:])
        self.assertEqual(before[1]["expected_gain"], after[1]["expected_gain"])
        self.assertNotEqual(before[1]["sign_mse"], after[1]["sign_mse"])

    def test_reject_misaligned(self):
        bad = self.q["mu"].copy()
        bad[0] += 10.
        for change in (dict(mu=bad), dict(layout=self.q["layout"]-1),
                       dict(first=self.p.first[::-1]), dict(sd=0.*self.q["sd"])):
            with self.assertRaises(ValueError):
                observe.diagnose(dict(self.q, **change), self.y, "demo")
        with self.assertRaises(ValueError):
            observe.diagnose(self.q, 0.*self.y, "demo")


if __name__ == "__main__":
    unittest.main()
