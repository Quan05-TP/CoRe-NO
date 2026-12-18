"""Simulated score receipts only. No downloaded data or withheld files."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import audit, panels, review


def _simulate(root):
    tasks = ["AIR", "MSLP", "SST", "Solid"]
    arms = ["Resolve", "NoChange", *review.EXTERNAL]
    seeds = [17, 41]
    cache = root / "cache"
    labels = root / "labels"
    for t in tasks:
        for split in ("train", "val", "test"):
            group = np.array([f"{split}-{i}" for i in range(8)])
            if split == "test" and t in audit.EARTH:
                group = np.array([f"{t}-{y}-{m:02d}" for y in range(2015, 2025)
                                  for m in range(1, 13)])
            n = len(group)
            x = np.zeros((n, 3, 20, 20), dtype="f4")
            x[:, 1:, :5] = 1.
            packet = dict(x=x, group=group)
            y = np.zeros((n, 100), "f4")
            if split == "train":
                packet.update(mean=np.zeros((20, 20), "f4"), scale=1.)
            if split != "test":
                packet["y"] = y
            path = cache / f"{t}.{split}.npz"
            panels.save(path, **packet)
        panels.save(labels / f"{t}.npz", group=group, y=y)
        base = 1.+np.arange(n)[:, None]
        for i, arm in enumerate(arms):
            for s in seeds:
                # NoChange is best overall. Mean is best external control.
                factor = .5 if i == 1 else (1. if i == 0 else i)
                pred = factor*base+np.zeros_like(y)
                if arm == "Resolve":
                    pred += base**2 / (4*n)
                meta = dict(task=t, arm=arm, seed=s, steps=0, params=0, budget=90.,
                            seconds=.05, inference=.002, panel=panels.digest(path))
                panels.save(root / "forecast" / f"{t}.{arm}.{s}.npz",
                            pred=pred, meta=json.dumps(meta))
    digest = audit.commit(root, cache, tasks, arms, seeds)
    audit.score(root, cache, labels, digest)


def _csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


class ReviewTest(unittest.TestCase):
    def test_synchronized_seed_object_draws(self):
        rng = np.random.default_rng(25)
        weights = rng.multinomial(3, [.3, .3, .4], size=500)/3.
        for n in (10, 5):
            values = rng.random((2, 3, n))
            first = review._draw("AIR", values, weights)
            for t in ("MSLP", "SST"):
                np.testing.assert_array_equal(review._draw(t, values, weights), first)
            self.assertFalse(np.array_equal(first, review._draw("Solid", values, weights)))

    def test_exact_cancellation_in_synchronized_average(self):
        tasks = ("AIR", "SST")
        arms = ("Resolve", *review.EXTERNAL)
        seeds = (7, 8)
        obj = np.linspace(.1, 1.9, 10)
        data = {}
        for t in tasks:
            for a in arms:
                error = np.ones(10)
                if a == "Resolve":
                    error = obj if t == "AIR" else 2.-obj
                for s in seeds:
                    data[t,a,s] = dict(errors=error, budget=1., seconds=.01, inference=.1,
                                       params=0, steps=0, distinct="same")
        for together in (False, True):
            tables, _ = review._tables(data, tasks, arms, seeds, 500, together)
            row = next(r for r in tables["ratios"] if
                       r["comparison"] == review.EXT and r["metric"] == "arithmetic")
            np.testing.assert_allclose([row[k] for k in ("ratio", "lo95", "hi95")], 1., atol=1.e-12)
            self.assertLess(tables["contrasts"][0]["lo95"], .99)

    def test_report_integrity_minima_and_sensitivity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _simulate(root)
            out = review.review(root, draws=100)
            for name, count in (("abs", 10), ("delta", 5)):
                directory = out / name
                rows = _csv(directory / "contrasts.csv")
                annual = [r for r in rows if r["task"] == "AIR"]
                self.assertTrue(all(int(r["objects"]) == count for r in annual))
                self.assertEqual(len(_csv(directory / "costs.csv")), 48)
                self.assertEqual(len(_csv(directory / "per_seed.csv")), len(rows)*2)
                full, external = annual[:2]
                self.assertEqual((full["comparison"], full["control"]), ("test_minimum", "NoChange"))
                self.assertEqual((external["comparison"], external["control"]), (review.EXT, "Mean"))
                self.assertGreater(float(full["ratio"]), 1.)
                self.assertLess(float(external["ratio"]), 1.)
                self.assertLessEqual(float(external["sim_lo95"]), float(external["ratio"]))
                self.assertGreaterEqual(float(external["sim_hi95"]), float(external["ratio"]))
            blocks = _csv(out / "blocks.csv")
            rows = [r for r in blocks if r["task"] == "AIR" and r["mode"] == "abs" and
                    r["comparison"] == review.EXT]
            self.assertEqual([int(r["units"]) for r in rows], [10, 5])
            self.assertAlmostEqual(*[float(r["ratio"]) for r in rows])
            receipt = json.loads((out / "audit.json").read_bytes())
            for name, pin in receipt["output_sha256"].items():
                self.assertEqual(panels.digest(out / name), pin)
            path = root / "deltas/Solid.Resolve.17.json"
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                review.review(root, draws=100, out=root / "other")
            self.assertFalse((root / "other").exists())


if __name__ == "__main__":
    unittest.main()
