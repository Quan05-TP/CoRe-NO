"""Reproducible tests on synthetic archives with no downloaded data."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evolve import review
from . import diagnostics as diag


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "raw"
        self.root = Path(tmp.name) / "root"
        self.raw.mkdir()
        for folder in ("pred", "var", "timing"):
            (self.root / folder).mkdir(parents=True)
        y = np.zeros((8, 2, 100), dtype=np.float32)
        y[:, 1] = np.arange(1, 9)[:, None]
        ids = [f"Rayleigh_1e{6+i//4}_Prandtl_2-{i:03d}" for i in range(8)]
        np.savez(self.raw / "RB.test.npz", x=np.zeros((8, 5, 20, 20)), y=y, group=ids)
        for seed in range(2):
            for arm, mult in (("Half", .5), ("Reverse", -1.), ("Stop", 0.)):
                key = f"RB.{arm}.{seed}"
                pred = self.root / "pred" / (key + ".npz")
                np.savez(pred, pred=y * mult)
                if arm == "Half":
                    var = self.root / "var" / (key + ".npz")
                    np.savez(var, var=np.ones_like(y))
                    rec = dict(prediction_sha256=review._sha(pred.read_bytes()),
                               variance_sha256=review._sha(var.read_bytes()))
                    (self.root / "timing" / (key + ".json")).write_text(json.dumps(rec))
        args = self.raw, self.root, ["RB"], ["Half", "Reverse", "Stop"], [0, 1]
        review.score(*args, review.freeze(*args))

    def run_audit(self):
        return diag.diagnose(self.raw, self.root, 200)

    def test_motion_bounds_and_equal_ties(self):
        self.assertEqual(self.run_audit(), self.run_audit())
        motion = {r["arm"]: r for r in rows(self.root / "motion.csv")}
        half = motion["Half"]
        self.assertEqual(half["blocks"], "2")
        for k in ("pooled_skill", "mean_skill", "main_lo95", "block_hi95", "crossed_lo95"):
            self.assertAlmostEqual(float(half[k]), .75)
        self.assertAlmostEqual(float(half["direction_floor"]), 0.)
        self.assertAlmostEqual(float(half["amplitude_excess"]), .25)
        self.assertAlmostEqual(float(motion["Reverse"]["pooled_skill"]), -3.)
        self.assertAlmostEqual(float(motion["Reverse"]["direction_floor"]), 1.)
        self.assertEqual(motion["Stop"]["cosine"], "")
        self.assertAlmostEqual(float(motion["Stop"]["pooled_skill"]), 0.)
        self.assertEqual(len(rows(self.root / "trajectory_skill.csv")), 24)
        u, = rows(self.root / "uncertainty.csv")
        self.assertAlmostEqual(float(u["coverage90"]), 11 / 16)
        self.assertAlmostEqual(float(u["mean_sd"]), 1.)
        self.assertAlmostEqual(float(u["risk_low25"]), float(u["risk_high25"]))

    def test_variance_invalid_or_missing(self):
        f = self.root / "var" / "RB.Half.0.npz"
        np.savez(f, var=np.zeros((8, 2, 100)))
        with self.assertRaisesRegex(ValueError, "changed variance"):
            self.run_audit()
        (self.root / "timing" / "RB.Half.0.json").unlink()
        np.savez(f, var=-np.ones((8, 2, 100)))
        with self.assertRaisesRegex(ValueError, "invalid variance"):
            self.run_audit()
        f.unlink()
        with self.assertRaisesRegex(ValueError, "partial variance"):
            self.run_audit()

    def test_tamper(self):
        for path in (self.root / "scores" / "RB.Half.0.npz", self.raw / "RB.test.npz",
                     self.root / "pred" / "RB.Half.1.npz"):
            raw = path.read_bytes()
            path.write_bytes(raw + b"changed")
            with self.assertRaises(ValueError):
                self.run_audit()
            path.write_bytes(raw)

    def test_stationary_truth(self):
        y = np.ones((2, 2, 100))
        motion, detail = diag.compare("CFD", ("a", "b"), ["X"], y, [y[None]], 100)
        for k in ("relative_mse", "pooled_skill", "cosine", "main_hi95", "mean_skill"):
            self.assertIsNone(motion[0][k])
        self.assertIsNone(detail[0]["skill"])

    def test_zero_variance(self):
        err = np.zeros((2, 4, 2, 100))
        err[:, -1] = 1.
        out = diag.uncertainty(err, err**2)
        self.assertTrue(np.isfinite(out["nll"]))
        self.assertAlmostEqual(out["coverage90"], 1.)
        self.assertAlmostEqual(out["floor_fraction"], .75)
        self.assertAlmostEqual(out["risk_low25"], 0.)
        self.assertAlmostEqual(out["risk_high25"], 1.)
