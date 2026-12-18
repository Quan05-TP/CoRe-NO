"""Manufactured-only regression tests for the registration and scoring protocol."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import audit, panels
from unified import stats


class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.forecast = self.root / "forecast"
        self.forecast.mkdir()
        self.labels = self.root / "labels"
        self.labels.mkdir()
        self.cache = self.root / "sparse"
        self.cache.mkdir()
        self.tasks = ("Solid", "AIR")
        self.arms = ("Shared", "Analytic")
        self.seeds = (2, 3)
        for task in self.tasks:
            n = 120 if task == "AIR" else 7
            for split, count in (("train", 6), ("val", 2), ("test", n)):
                group = np.array([f"{task}-{split}-{i}" for i in range(count)])
                if task == "AIR" and split == "test":
                    group = np.array([f"AIR-{y}-{m:02d}" for y in range(2015, 2025)
                                      for m in range(1, 13)])
                f = np.ones((count, 20, 20), "f4")
                x = panels.inputs(f, np.zeros((20, 20)), 1., "sparse")
                z = dict(group=group, x=x)
                y = np.broadcast_to(np.arange(count, dtype="f4")[:, None], (count, 100))
                if split == "train":
                    z.update(mean=np.zeros((20, 20), "f4"), scale=np.float64(1))
                if split != "test":
                    z.update(y=y)
                else:
                    panels.save(self.labels / f"{task}.npz", group=group, y=y)
                path = self.cache / f"{task}.{split}.npz"
                panels.save(path, **z)
            for j, arm in enumerate(self.arms):
                for seed in self.seeds:
                    meta = dict(task=task, arm=arm, seed=seed, steps=0 if j else 2048,
                                panel=panels.digest(path), params=10, budget=1.,
                                seconds=.3, inference=.04, training="mock")
                    pred = (2+j)*y
                    panels.save(self.forecast / f"{task}.{arm}.{seed}.npz",
                                pred=pred, meta=np.array(json.dumps(meta)))
        self.file = self.forecast / "Solid.Shared.2.npz"

    def commit(self):
        return audit.commit(self.root, self.cache, self.tasks, self.arms, self.seeds)

    def score(self, digest):
        return audit.score(self.root, self.cache, self.labels, digest)

    def test_absolute_delta_and_stats(self):
        digest = self.commit()
        self.assertEqual(digest, self.commit())
        self.assertEqual(digest, hashlib.sha256((self.root / "seal.json").read_bytes()).hexdigest())
        result = self.score(digest)
        self.assertEqual(result["forecasts"], 8)
        self.assertEqual(result["labels"]["Solid"]["unmatched"], 1)
        self.assertEqual(len(result["receipts"]), 24)
        for k, v in result["receipts"].items():
            self.assertEqual(panels.digest(self.root / k), v)
        for d in ("scores", "deltas"):
            table = stats.report(self.root / d, self.root / ("review-"+d),
                                 self.tasks, self.arms, self.seeds, draws=100)
            self.assertEqual(table["contrasts"][0]["ratio"], .5)
        row = json.loads((self.root / "scores/AIR.Shared.2.json").read_bytes())
        self.assertEqual(row["errors"], [5.5+12*i for i in range(10)])
        self.assertEqual(row["groups"], [str(y) for y in range(2015, 2025)])
        self.assertEqual(row["training"], "mock")
        delta = json.loads((self.root / "deltas/AIR.Shared.2.json").read_bytes())
        self.assertEqual(delta["errors"], [12.]*5)
        self.assertEqual(delta["groups"][-1], "2023-2024")
        for task, count, gap in [("Solid", 7, 1), ("AIR", 120, 12)]:
            z = panels.read(self.root / "raw" / f"{task}.Shared.2.npz")
            self.assertEqual(set(z), {"errors", "delta", "group"})
            np.testing.assert_array_equal(z["errors"], np.arange(count))
            np.testing.assert_array_equal(z["delta"], np.full(count//2, gap))
            self.assertEqual(len(z["group"]), count)
        with self.assertRaisesRegex(ValueError, "fresh score"):
            self.score(digest)

    def test_monthly_alignment_and_no_hidden_signal(self):
        path = self.cache / "AIR.test.npz"
        valid = panels.read(path)
        np.savez(path, x=valid["x"], group=np.roll(valid["group"], 1))
        with self.assertRaisesRegex(ValueError, "monthly holdout order"):
            self.commit()
        for channel in range(3):
            packet = valid["x"].copy()
            packet[:, channel, 5, 5] = 1.
            np.savez(path, x=packet, group=valid["group"])
            with self.assertRaisesRegex(ValueError, "hidden input"):
                self.commit()
        np.savez(path, **valid, y=np.ones((120, 100)))
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            self.commit()

    def test_unmatched_or_invalid_fit(self):
        p = panels.read(self.file)
        meta = json.loads(p["meta"].item())
        for update in (dict(steps=2047), dict(steps=0), dict(steps=True),
                       dict(budget=1.1), dict(params=-1), dict(inference=-.1),
                       dict(seconds=1.01), dict(panel="different"), dict(seed=3)):
            with self.subTest(update=update):
                np.savez(self.file, pred=p["pred"], meta=json.dumps(dict(meta, **update)))
                with self.assertRaises(ValueError):
                    self.commit()
        for field in (p["pred"][:, :-1], p["pred"]*np.nan):
            np.savez(self.file, pred=field, meta=p["meta"])
            with self.assertRaisesRegex(ValueError, "invalid prediction"):
                self.commit()
        self.file.rename(self.forecast / "Extra.Analytic.2.npz")
        with self.assertRaisesRegex(ValueError, "incomplete or foreign"):
            self.commit()

    def test_seal_and_forecast_tamper_before_opening_labels(self):
        digest = self.commit()
        fields = panels.read(self.file)
        np.savez(self.file, pred=fields["pred"]+.5, meta=fields["meta"])
        with patch.object(audit, "_evaluate", side_effect=AssertionError("read labels")):
            with self.assertRaisesRegex(ValueError, "untrusted seal"):
                self.score("wrong")
            with self.assertRaisesRegex(ValueError, "changed after commit"):
                self.score(digest)
            with self.assertRaisesRegex(ValueError, "already sealed"):
                self.commit()

    def test_label_order_rollback(self):
        digest = self.commit()
        path = self.labels / "AIR.npz"
        data = panels.read(path)
        np.savez(path, group=data["group"][::-1], y=data["y"])
        with self.assertRaisesRegex(ValueError, "label group order"):
            self.score(digest)
        for name in (*audit.OUTPUTS, "scored.json"):
            self.assertFalse((self.root / name).exists())

    def test_group_overlap_and_cache_change(self):
        digest = self.commit()
        path = self.cache / "Solid.train.npz"
        data = panels.read(path)
        np.savez(path, **dict(data, scale=2.))
        with self.assertRaisesRegex(ValueError, "changed after commit"):
            self.score(digest)
        data["group"][0] = "Solid-val-0"
        np.savez(path, **data)
        with self.assertRaisesRegex(ValueError, "overlapping splits"):
            self.commit()

    def test_actual_dense_preparation_on_fabricated_sources(self):
        src = self.root / "material"
        src.mkdir()
        rng = np.random.default_rng(17)
        for split, count in (("train", 12), ("val", 2), ("test", 4)):
            panels.save(src / f"Solid.{split}.npz",
                        field=rng.normal(size=(count, 20, 20)).astype("f4"),
                        group=np.array([f"{split}-{i}" for i in range(count)]))
        panels.prepare(src, self.root / "processed", "Solid")
        for layout in ("dense", "sparse"):
            pins, g = audit._panel(self.root / "processed" / layout, "Solid")
            self.assertEqual(len(pins), 3)
            self.assertEqual(g, [f"test-{i}" for i in range(4)])
