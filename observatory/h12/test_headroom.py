"""Synthetic checks of post-hoc bounds, independent of the H12 archive."""
import unittest

import numpy as np

from . import headroom as h


class HeadroomTests(unittest.TestCase):
    def test_average_seeds_before_deciding(self):
        # Seed-wise choice incorrectly gives zero for the first trajectory.
        errors = np.array([[[0., 8.], [4., 8.]] * 4,
                           [[6., 2.], [0., 2.]] * 4])
        row, detail = h.summarize("toy", "clock", "policy", h.PRIMARY,
                                  ("Active", "Fixed"), errors, np.array([2, 2]))
        self.assertEqual([d["oracle_choice"] for d in detail], ["Active", "Fixed"])
        self.assertEqual(row["reference_rmse"], 5.)
        self.assertEqual(row["best_constant"], "Fixed")
        self.assertAlmostEqual(row["constant_gain_pct"], 50.)
        self.assertAlmostEqual(row["oracle_gain_pct"], 60.)
        self.assertAlmostEqual(row["oracle_vs_constant_pct"], 20.)

    def test_layouts_and_method_menu(self):
        rows = [dict(task=t, policy=p, idx=i, group=str(i), layout=j if i % 2 else 0)
                for t in h.TASKS for j, p in enumerate(h.POLICIES) for i in range(64)]
        archive = {f"{b}.{p}.{t}.{a}": np.full((8, 64), 1. if a == "Mean" else 2.)
                   for t in h.TASKS for p in h.POLICIES for b in ("clock", "steps")
                   for a in (h.METHODS if p == "Active" else h.READERS)}
        summary, detail = h.analyze(archive, rows)
        self.assertEqual((len(summary), len(detail)), (32, 2048))
        for r in summary:
            self.assertEqual((r["n_layouts_1"], r["n_layouts_5"]), (32, 32))
            if r["vary"] == "reader":
                self.assertEqual((r["options"], r["best_constant"]), (26, "Mean"))
                self.assertEqual(r["oracle_gain_pct"], 50.)
            else:
                self.assertEqual((r["options"], r["best_constant"]), (5, "Active"))
        with self.assertRaises(ValueError):
            h.layout_counts(rows + rows[:1], h.TASKS[0], 64)
