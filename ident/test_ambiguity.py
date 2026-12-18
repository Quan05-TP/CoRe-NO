"""Synthetic development caches only. Run python -B -m unittest ident.test_ambiguity."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import ambiguity as amb, panels


class TestAmbiguity(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, layout, task, part, observed, center, group=None):
        mask = panels.sensor(layout)
        x = np.zeros((len(observed), 3, 20, 20), "f4")
        x[:, 0, mask] = np.asarray(observed)[:, None]
        x[:, 1:, mask] = 1.
        y = np.repeat(np.asarray(center, "f4")[:, None], panels.CORE.sum(), axis=1)
        if group is None:
            group = [part + str(i) for i in range(len(center))]
        data = dict(x=x, y=y, group=np.asarray(group))
        if part == "train":
            data.update(scale=np.array(2.), mean=np.zeros_like(x[0, 0]))
        panels.save(self.root/layout/f"{task}.{part}.npz", **data)

    def test_sharp_two_point_radius(self):
        self.save("dense", "Solid", "train", [.25], [-3])
        self.save("dense", "Solid", "val", [-.25], [5])
        _, pairs, stats, bounds = amb.analyze(self.root/"dense", "Solid", 10, eps=(.249, .25))
        low, high = bounds[:2]
        self.assertEqual(low["matched"], 0)
        self.assertEqual(high["matched"], 1)
        self.assertEqual(high["radius"], 4.)
        self.assertEqual(high["physical_radius"], 8.)
        self.assertEqual(pairs[0]["required_noise"], .25)
        self.assertEqual(stats[0]["value"], .5)
        # At the common exterior midpoint, center midpoint is optimal.
        a = np.linspace(-10, 10, 101)
        self.assertEqual(np.minimum.reduce(np.maximum(abs(a+3), abs(a-5))), high["radius"])
        self.assertEqual(bounds[-1]["admissible_pairs"], 0)

    def test_clean_collision_and_pair_selection(self):
        self.save("sparse", "CFD", "train", [0, 0, .5], [0, 10, 20])
        self.save("sparse", "CFD", "val", [0, 0, 9], [0, -2, 40])
        info, pairs, stats, bounds = amb.analyze(self.root/"sparse", "CFD", 100, eps=(0, .25))
        self.assertEqual(info["sensors"], 75)
        self.assertEqual(pairs[0]["reference"], "train0")
        self.assertEqual(pairs[0]["radius"], 0.)
        self.assertEqual(bounds[0]["reference"], "train1")
        self.assertEqual(bounds[0]["radius"], 6.)
        self.assertEqual(bounds[1]["radius"], 11.)
        self.assertEqual(bounds[2]["radius"], 1.)
        self.assertEqual(bounds[2]["admissible_pairs"], 1)
        self.assertEqual(next(r["value"] for r in stats if r["metric"] == "coverage"), 2/3)
        self.assertIn("object_lo", stats[0])

    def test_climate_excludes_same_year_and_preserves_blocks(self):
        self.save("dense", "AIR", "train", [0., .5], [99, 1], ["AIR-2001-01", "AIR-1999-01"])
        g = [f"AIR-{year}-{month:02d}" for year in range(2001, 2005) for month in (2, 3)]
        self.save("dense", "AIR", "val", [0]*8, range(8), g)
        meta, pairs, stats, bounds = amb.analyze(self.root/"dense", "AIR", 50, eps=(0.,))
        self.assertEqual(pairs[0]["reference"], "AIR-1999-01")
        self.assertEqual(meta["resampling"], {"1yr": 4, "2yr": 2})
        self.assertIn("2yr_lo", stats[0])
        self.assertEqual(bounds[-1]["admissible_pairs"], 24)
        for _, _, draws in amb._draws(np.arange(8)//2, True, 0, 100):
            np.testing.assert_array_equal(draws[:, 1::2], draws[:, ::2]+1)

    def test_outputs_and_strict_paths(self):
        for k in ("dense", "sparse"):
            self.save(k, "RB", "train", [0, 1], [0, 1])
            self.save(k, "RB", "val", [0, .5], [1, 0])
        out = self.root/"reports"
        allowed = {"RB.train.npz", "RB.val.npz"}
        original = panels.read
        def check(path):
            self.assertIn(path.name, allowed)
            return original(path)
        with patch.object(panels, "read", side_effect=check):
            info = amb.run(self.root, out, repeats=12)
        self.assertEqual([p["sensors"] for p in info["panels"]], [300, 75])
        obj = json.loads((out/"ambiguity.json").read_text())
        for key in ("pairs", "bounds", "summary"):
            with (out/(key+".csv")).open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(obj[key]))
        self.assertEqual(info, amb.run(self.root, out, repeats=12))

    def test_reject_different_observation_design(self):
        self.save("dense", "RB", "train", [0, 1], [0, 1])
        self.save("sparse", "RB", "val", [0, .5], [1, 0])
        (self.root/"sparse"/"RB.val.npz").rename(self.root/"dense"/"RB.val.npz")
        with self.assertRaisesRegex(ValueError, "different mask"):
            amb.analyze(self.root/"dense", "RB", 10)
