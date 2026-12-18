"""In-memory simulations only. Nothing here calls a real label provider."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import panels, seal, stats, truth


class TestSeal(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.forecast = self.root / "forecast"
        self.forecast.mkdir()
        self.tasks = ["Drift", "SC"]
        self.arms = ["Shared", "Kernel"]
        self.seeds = [2, 3]
        self.data = {}
        for t, n in zip(self.tasks, (panels.N["test"], 1000)):
            x = dict(q=np.broadcast_to([[.1, .2], [.2, .1]], (n, 2, 2)),
                     w=np.tile([.75, .25], (n, 1)),
                     group=np.array([f"{t}-{k}" for k in range(n)]))
            panels.save(self.cache / f"{t}.test.npz", dict(x, f=np.ones((n, 2, 1, 6))))
            y = np.zeros((n, 2, 1), "f")
            grids = {} if t == "SC" else {name: y+1./(j+1) for j,name in enumerate(seal.GRIDS)}
            self.data[t] = dict(x, y=y, finer=grids, seconds={k: .7 for k in grids})
            for j, a in enumerate(self.arms):
                for seed in self.seeds:
                    p = y.copy()
                    p[:, 1, 0] = 2.*(1+j)*np.arange(n)
                    meta = dict(task=t, arm=a, seed=seed, seconds=.5, steps=100,
                                params=99, inference=.12, budget=5.,
                                panel=panels.panel(self.cache, t, "test"))
                    np.savez(self.forecast / f"{t}.{a}.{seed}.npz", pred=p,
                             meta=np.array(json.dumps(meta)))
        self.path = self.forecast / "Drift.Shared.2.npz"
        mock = patch.object(truth, "truth", side_effect=lambda t, s, n: self.data[t])
        self.labels = mock.start()
        self.addCleanup(mock.stop)

    def commit(self):
        return seal.commit(self.root, self.cache, self.tasks, self.arms, self.seeds)

    def test_review_and_delta(self):
        digest = self.commit()
        self.assertEqual(digest, self.commit())
        raw = (self.root / "seal.json").read_bytes()
        self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
        self.labels.assert_not_called()
        result = seal.score(self.root, self.cache, digest)
        self.assertEqual(self.labels.call_count, 2)
        self.assertEqual(len(result["receipts"]), 32)
        for key, pin in result["receipts"].items():
            self.assertEqual(hashlib.sha256((self.root / key).read_bytes()).hexdigest(), pin)
        for d in seal.OUTPUTS:
            num = d.startswith("numeric")
            tables = stats.report(self.root / d, self.root / ("audit-" + d),
                                  ["Drift"] if num else self.tasks,
                                  list(seal.GRIDS) if num else self.arms, self.seeds,
                                  primary="Grid22" if num else "Shared", draws=100)
            self.assertEqual(tables["costs"][0]["inference"], .7 if num else .12)
        row = json.loads((self.root / "scores/SC.Shared.2.json").read_bytes())
        self.assertEqual(row["errors"], list(range(1000)))
        self.assertEqual(row["median"], 499.5)
        delta = json.loads((self.root / "deltas/SC.Shared.2.json").read_bytes())
        self.assertEqual(delta["errors"], [4.]*500)
        groups = [g for pair in delta["groups"] for g in json.loads(pair)]
        self.assertCountEqual(groups, row["groups"])
        self.assertEqual(groups[:2], ["SC-0", "SC-4"])

    def test_edited_forecast_or_digest(self):
        digest = self.commit()
        with self.assertRaises(ValueError):
            seal.score(self.root, self.cache, "bad")
        with np.load(self.path) as z:
            bad = dict(pred=z["pred"]+.5, meta=z["meta"])
        np.savez(self.path, **bad)
        with self.assertRaises(ValueError):
            seal.score(self.root, self.cache, digest)
        with self.assertRaises(ValueError):
            self.commit()
        self.labels.assert_not_called()

    def test_missing_unplanned_invalid(self):
        other = self.forecast / "Drift.Extra.2.npz"
        other.write_bytes(self.path.read_bytes())
        with self.assertRaises(ValueError):
            self.commit()
        other.unlink()
        with np.load(self.path) as z:
            pred, meta = z["pred"], json.loads(z["meta"].item())
        self.path.unlink()
        with self.assertRaises(ValueError):
            self.commit()
        for field in (dict(seed=3), dict(seconds=-5), dict(budget=99), dict(panel="wrong")):
            np.savez(self.path, pred=pred, meta=json.dumps(dict(meta, **field)))
            with self.assertRaises(ValueError):
                self.commit()
        np.savez(self.path, pred=pred*np.nan, meta=json.dumps(meta))
        with self.assertRaises(ValueError):
            self.commit()
        self.labels.assert_not_called()

    def test_wrong_pairing(self):
        p = self.cache / "SC.test.npz"
        with np.load(p) as z:
            data = dict(z)
        data["q"][4] = data["q"][4, ::-1]
        np.savez(p, **data)
        with self.assertRaisesRegex(ValueError, "paired query order"):
            self.commit()
        self.labels.assert_not_called()

    def test_reference_alignment_no_partial_publish(self):
        digest = self.commit()
        self.data["SC"]["group"] = self.data["SC"]["group"][::-1]
        with self.assertRaisesRegex(ValueError, "panels disagree"):
            seal.score(self.root, self.cache, digest)
        for d in (*seal.OUTPUTS, "scored.json"):
            self.assertFalse((self.root / d).exists())
