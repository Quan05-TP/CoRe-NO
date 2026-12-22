"""Synthetic-only tests for the post-score value audit."""
import unittest
from unittest.mock import patch
import numpy as np

from . import laws, menu, policy, value


class ValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        cls.x = rng.normal(size=(6, 9, 3, 20, 20)).astype("f4")
        cls.x[..., 5:15, 5:15] = 0
        cls.x[0, ...] = 0
        cls.y = rng.normal(size=(6, 16))
        cls.pilot, cls.plans = value.predictions(cls.x)

    def test_pilot_reuses_average_rule(self):
        raw = menu.select(self.x, menu.FIRST)
        scale = raw.std(axis=1, keepdims=True).clip(1.e-8)
        z = ((raw - raw.mean(1, keepdims=True)) / scale).astype("f4")
        with patch.object(laws, "build", return_value=laws.pilot()):
            features = laws.posterior(z, 0)[0].astype("f4")
        np.testing.assert_allclose(self.pilot, policy.aggregate(features) * scale, atol=1.e-10)
        self.assertTrue(np.all(self.plans[0] == 0))
        poison = np.full_like(self.x, np.nan)
        cells = tuple(menu.FIRST.T)
        poison[(slice(None),) + cells] = self.x[(slice(None),) + cells]
        np.testing.assert_array_equal(value.pilot_average(poison), self.pilot)

    def test_replay_is_paired_and_rejects_changed_error(self):
        ids = np.array([1, 1, 4, 7, 36, 43])
        decisions = {"Active": ids}
        z, scale = menu.normalize(menu.select(self.x, menu.PLANS[ids]), ids)
        pred = np.empty_like(self.y)
        for k in np.unique(ids):
            ix = ids == k
            feat = np.concatenate(laws.posterior(z[ix].astype("f4"), k), 2).astype("f4")
            pred[ix] = policy.aggregate(feat) * scale[ix]
        archive = {b + ".toy.Active.Average": np.tile(value.rmse(pred, self.y), (8, 1))
                   for b in ("clock", "steps")}
        value.replay("toy", self.plans, self.y, decisions, archive)
        archive["steps.toy.Active.Average"][7, -1] += .1
        with self.assertRaises(ValueError):
            value.replay("toy", self.plans, self.y, decisions, archive)

    def test_restricted_oracles_and_matched_replacements(self):
        ids = np.arange(len(menu.PLANS))
        all_fields = np.array(menu.ACTIONS)
        for j in range(3):
            after = all_fields[value.replace_one(ids, j)]
            expected = all_fields.copy()
            expected[:, j] = 0
            np.testing.assert_array_equal(after, expected)
        self.assertEqual([int(m.sum()) for m in value.MENUS.values()], [48, 24, 12, 6, 8])
        errors = np.ones((2, len(ids)))
        errors[0, 47], errors[1, 3] = 0, 0
        constant, best = value.oracles(errors, value.MENUS["all"])
        self.assertEqual(len(set(constant)), 1)
        np.testing.assert_array_equal(best, [47, 3])
        for key, mask in value.MENUS.items():
            const, best = value.oracles(errors, mask)
            self.assertTrue(mask[best].all() and mask[const].all())
            self.assertTrue((errors[np.arange(2), best] <= errors[np.arange(2), const]).all())

    def test_effects_and_summary(self):
        y = np.array([[1., -1.], [2., -2.]])
        r = value.contrast(y, -y, y)
        self.assertEqual((r["rmse_gain_pct"], r["mse_gain_pct"], r["gain_pp"]), (100, 100, 400))
        self.assertEqual(r["sign_gain_pp"], 100.)
        self.assertEqual(value.contrast(y, y, y)["rmse_gain_pct"], "")
        ids = np.array([0, 0, 0, 0, 0, 47])
        decisions = {name: ids for name in menu.POLICIES}
        summary, matches, choices = value.analyze("toy", self.pilot, self.plans, self.y, decisions)
        self.assertEqual((len(summary), len(matches), len(choices)), (67, 6, 30))
        self.assertTrue(all(r["n"] == 1 for r in matches if r["subset"] == "enabled"))
        self.assertEqual(next(r for r in summary if r["name"] == "Active")["vs_active_pct"], 0)


if __name__ == "__main__":
    unittest.main()
