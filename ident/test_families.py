"""Simulation-only checks of paired family aggregation and sealed CLI input."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import audit, families, panels, review


ARMS = ["Resolve", "NoScreen", *review.EXTERNAL]
SEEDS = list(range(8))


def _data(seeds=SEEDS):
    records = {}
    for t in families.TASKS:
        for a in ARMS:
            for s in seeds:
                # Deliberately stronger project ablation must stay out of
                # the external denominator, even when main loses to it.
                level = (0.5 if t in audit.EARTH else 1.25) if a == "Resolve" else (
                         .01 if a == "NoScreen" else 1. if a == "Mean" else 2.)
                records[t,a,s] = dict(errors=np.full(10, level), distinct="fixed")
    return records


def _fixture(root):
    cache, labels = root / "cache", root / "labels"
    seeds = SEEDS[:2]
    for t in families.TASKS:
        for split in ("train", "val", "test"):
            group = np.array([f"{t}-{split}-{i}" for i in range(8)])
            if t in audit.EARTH and split == "test":
                group = np.array([f"{t}-{y}-{m:02d}" for y in audit.YEARS for m in range(1, 13)])
            x = np.zeros((len(group), 3, 20, 20), "f4")
            x[:, 1:, :5] = 1.
            packet = dict(group=group, x=x)
            y = np.zeros((len(group), 100), "f4")
            if split == "train":
                packet.update(mean=np.zeros((20, 20), "f4"), scale=1.)
            if split != "test":
                packet["y"] = y
            p = cache / f"{t}.{split}.npz"
            panels.save(p, **packet)
        panels.save(labels / f"{t}.npz", y=y, group=group)
        for i,a in enumerate(ARMS):
            for s in seeds:
                pmeta = dict(task=t, arm=a, seed=s, seconds=.01, steps=0, params=0,
                             inference=.01, budget=5., panel=panels.digest(p))
                pred = (1.+np.arange(len(group))[:, None])*(i+1)+y
                panels.save(root/"forecast"/f"{t}.{a}.{s}.npz", pred=pred, meta=json.dumps(pmeta))
    digest = audit.commit(root, cache, families.TASKS, ARMS, seeds)
    audit.score(root, cache, labels, digest)


class FamiliesTest(unittest.TestCase):
    def test_equal_families_and_seed_count(self):
        data = _data()
        tables = families._tables(data, "abs", ARMS, SEEDS, 100)
        macro = tables["aggregate"][0]
        self.assertAlmostEqual(macro["ratio"], 1.1)
        self.assertEqual(macro["family_wins"], 1)
        self.assertEqual(macro["task_wins"], 3)
        self.assertEqual(macro["seed_wins"], 0)
        self.assertAlmostEqual(macro["omit_family_max"], 1.25)
        self.assertEqual(tables["family"][0]["seed_wins"], 8)
        self.assertEqual(tables["task"][0]["control"], "Mean")
        self.assertEqual(tables["task"][0]["objects"], 10)
        self.assertEqual(tables["task"][0]["distinct_predictions"], 1)
        self.assertAlmostEqual(sum(r["task_weight"] for r in tables["task"]
                                   if r["arm"] == "Resolve"), 1.)

    def test_canceling_years_and_nested_repeats(self):
        records = _data()
        for s in SEEDS:
            x = np.linspace(-.4, .4, 10)+(.03 if s % 2 == 0 else -.03)
            records["AIR","Resolve",s]["errors"] += x
            records["MSLP","Resolve",s]["errors"] -= x
        tables = families._tables(records, "abs", ARMS, SEEDS, 300)
        annual = tables["family"][0]
        for k in ("lo95", "hi95", "crossed_lo95", "crossed_hi95", "block_lo95", "block_hi95"):
            self.assertAlmostEqual(annual[k], .5)
        first = tables["task"][0]
        self.assertLess(first["lo95"], .5)
        # Duplicating identical pairs of training seeds leaves the main
        # interval unchanged. A seed-object Cartesian pool would shrink it.
        short = families._tables(records, "abs", ARMS, SEEDS[:2], 300)["task"][0]
        for k in ("lo95", "hi95", "ratio"):
            self.assertAlmostEqual(first[k], short[k])

    def test_control_reselection_and_stability(self):
        data = _data()
        for s in SEEDS:
            data["Solid","Mean",s]["errors"] = np.array([.5, 1.5]*5)
            data["Solid","Ridge",s]["errors"] = np.array([1.5, .5]*5)
            data["Solid","Resolve",s]["errors"] = np.full(10, .8 if s < 7 else 2.5)
        result, info = families._task(data, "Solid", ARMS, SEEDS, 500, "abs")
        self.assertGreater(info["selection"], .1)
        self.assertLess(info["selection"], .9)
        self.assertTrue((result["draw"][:,0] >= result["ratio"][0]-1.e-12).all())
        self.assertTrue((result["draw"][:,0] > result["ratio"][0]+.1).any())
        row, _ = families._summarize(result, "Resolve", 0, "abs", "task", "Solid", SEEDS)
        self.assertEqual(row["seed_wins"], 7)
        self.assertAlmostEqual(row["omit_seed_min"], .8)
        self.assertFalse(row["all_seeds_favor"])

    def test_signed_receipts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            _fixture(root)
            dest = families.report(root, draws=100)
            stamp = json.loads((dest / "audit.json").read_bytes())
            for k, digest in stamp["output_sha256"].items():
                self.assertEqual(panels.digest(dest / k), digest)
            with (dest / "aggregate.csv").open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({r["mode"] for r in rows}, {"abs", "delta"})
            self.assertEqual(len(rows), 2*len(ARMS))
            self.assertAlmostEqual(float(rows[0]["ratio"]), 1./3.)
            path = root / "scores/Solid.Resolve.0.json"
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                families.report(root, draws=100, out=root/"bad")
            self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
