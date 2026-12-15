"""In-memory paired score and integrity checks for universal.stats."""
import csv
import io
import json
import unittest
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import stats
else:
    import stats


def pack(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, contents in files.items():
            z.writestr(name, contents)
    return buf.getvalue()


def score(x):
    keys = [f"test-{part}-{i}" for part in ("id", "ood") for i in range(3)]
    return dict(error=float(np.sqrt(x.mean())), groups=len(x),
                mse_by_group=dict(reversed(list(zip(keys, x.tolist())))),
                physical_rmse=(np.sqrt(x.mean(0))*[2., 5.]).tolist())


def fixture():
    rng = np.random.default_rng(184)
    a = rng.lognormal(size=(3, 6, 2)) * np.array([.2, 1., 5.])[:, None, None]
    b = rng.lognormal(size=(3, 6, 2))
    old, new = {"manifest.json": b"{}"}, {"manifest.json": b"{}"}
    metrics, rec, contrasts, data = io.StringIO(), {}, {}, {"CH": {}}
    w = csv.writer(metrics)
    w.writerow("task view method seed validation primary_nrmse groups".split())
    for m, val, arr in [("P", .01, a), ("S", .02, b), ("A", .1, b*.25), ("B", .05, b)]:
        for i, s in enumerate(stats.SEEDS):
            run = f"CH-{m}-{s}"
            doc = dict(run=run, checkpoint_sha256="123", views={})
            rec[run] = dict(checkpoint_sha256="123", views={})
            for v in stats.SCALES:
                doc["views"][v] = score(arr[i])
                w.writerow(["CH", v, m, s, val, np.sqrt(arr[i].mean()), 6])
                rec[run]["views"][v] = dict(physical_factor=1, group_mse=arr[i].mean(1).tolist())
                contrasts["CH/"+v] = {"reference": "B"}
            full = json.dumps(doc).encode()
            rec[run]["score_sha256"] = stats.digest(full)
            if run == "CH-P-13":
                new["runs/"+run+"/scores.json"] = full
    old["metrics.csv"] = metrics.getvalue()
    old["summary.json"] = json.dumps(dict(contrasts=contrasts))
    old["score_receipts.json"] = json.dumps(rec)
    for v in stats.SCALES:
        data["CH"][v] = {k: {s: score(arr[i]) for i, s in enumerate(stats.SEEDS)}
                         for k, arr in (("Unified", a), ("Baseline", b))}
    return pack(old), new, data, a, b


class Statistics(unittest.TestCase):
    def setUp(self):
        self.old, self.new, self.data, self.a, self.b = fixture()

    def run_case(self, **options):
        self.new["scores.json"] = json.dumps(self.data)
        return stats.analyze(self.old, pack(self.new), draws=617, seed=1,
                             original_sha256=stats.digest(self.old), **options)

    def test_bootstrap_and_subsets(self):
        rows, ranking, meta = self.run_case()
        self.assertEqual(len(ranking), 8)
        self.assertEqual(meta["primary_tests"], 1)
        self.assertIn("LK/test", meta["missing"])
        self.assertEqual(len(rows), 4*3*5)
        result = next(r for r in rows if r["view"] == "test" and r["role"] == "validation"
                      and r["subset"] == "all")
        a, b = self.a.mean(-1), self.b.mean(-1)
        self.assertEqual(result["reference"], "B")
        self.assertAlmostEqual(result["p_holm"], min(1., 7*result["p_centered"]))
        self.assertAlmostEqual(result["candidate_rmse"], np.sqrt(a.mean()))
        self.assertAlmostEqual(result["gain_pct"], 100*(1-np.sqrt(a.mean()/b.mean())))
        self.assertEqual(result["group_wins"], (a.mean(0) < b.mean(0)).sum())
        for i, s in enumerate(stats.SEEDS):
            self.assertAlmostEqual(result["gain_"+s+"_pct"], 100*(1-np.sqrt(a[i].mean()/b[i].mean())))
        ids = np.random.default_rng([1, stats.TASKS.index("CH"), 0]).integers(6, size=(617, 6))
        boot = 100*(1-np.sqrt(a[:, ids].mean((0, 2))/b[:, ids].mean((0, 2))))
        np.testing.assert_allclose([result["gain_lo"], result["gain_hi"]], np.percentile(boot, [2.5, 97.5]))
        loo = [100*(1-np.sqrt(np.delete(a, i, 1).mean()/np.delete(b, i, 1).mean())) for i in range(6)]
        self.assertAlmostEqual(result["min_loo_gain_pct"], min(loo))
        self.assertAlmostEqual(result["max_loo_gain_pct"], max(loo))
        for row in rows:
            if row["role"] == "test_best":
                self.assertEqual(row["reference"], "A")
                self.assertIsNone(row["p_holm"])
            if row["subset"] == "ood":
                self.assertAlmostEqual(row["candidate_rmse"], np.sqrt(a[:, 3:].mean()))
            if row["reference"] == "P":
                self.assertAlmostEqual(row["gain_pct"], 0.)
                self.assertEqual(row["p_centered"], 1.)

    def test_hash_and_identity(self):
        with self.assertRaisesRegex(ValueError, "new ZIP hash"):
            self.run_case(new_sha256="missing")
        with self.assertRaisesRegex(ValueError, "original ZIP hash"):
            stats.analyze(self.old, pack(self.new))
        self.new["manifest.json"] = b"changed"
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            self.run_case()
        self.new["manifest.json"] = b"{}"
        self.new["runs/CH-P-13/scores.json"] += b" "
        with self.assertRaisesRegex(ValueError, "original score hash"):
            self.run_case()

    def test_units_and_group_id(self):
        entry = self.data["CH"]["test"]["Unified"]["13"]
        entry["physical_rmse"][0] *= 2
        with self.assertRaisesRegex(ValueError, "physical unit"):
            self.run_case()
        entry["physical_rmse"][0] /= 2
        by = entry["mse_by_group"]
        by["test-id-different"] = by.pop("test-id-0")
        with self.assertRaisesRegex(ValueError, "unpaired group IDs"):
            self.run_case()

    def test_incomplete_seed(self):
        del self.data["CH"]["test"]["Unified"]["13"]
        rows, _, meta = self.run_case()
        self.assertTrue(any("expected seeds" in m for m in meta["missing"]))
        self.assertFalse(any(r["view"] == "test" for r in rows))

    def test_fail_closed_on_missing_anchor(self):
        del self.new["runs/CH-P-13/scores.json"]
        with self.assertRaisesRegex(ValueError, "missing group ID"):
            self.run_case()
        rows, _, meta = self.run_case(allow_anonymous=True)
        self.assertEqual(meta["primary_tests"], 0)
        self.assertTrue(all(not r["group_ids_verified"] and r["p_holm"] is None for r in rows))

    def test_zero_reference_and_holm(self):
        a, b = np.ones((3, 5)), np.zeros((3, 5))
        r = stats.contrast(a, b, np.ones(9), np.zeros(9))
        for name in ("gain_pct", "gain_lo", "gain_hi", "min_loo_gain_pct", "median_gain_pct"):
            self.assertIsNone(r[name])
        rows = [dict(p_centered=x) for x in (.08, .019, .02)]
        stats.holm(rows, 3)
        np.testing.assert_allclose([r["p_holm"] for r in rows], [.08, .057, .057])

    def test_secondary_metrics(self):
        thermal = {"paired_response_error_rms": .3, "ood": {"response_rmse": .7}}
        for field in ("thermal_stats", "thermal"):
            self.assertAlmostEqual(stats.sensitivity("CH", [{field: thermal}], "all"), .3)
            self.assertAlmostEqual(stats.sensitivity("CH", [{field: thermal}], "ood"), .7)
        rows = [{"weather_cell_balanced": {"error": x}} for x in (1., 3.)]
        self.assertAlmostEqual(stats.sensitivity("LK", rows, "all"), np.sqrt(5))
        self.assertIsNone(stats.sensitivity("LK", rows+[{}], "all"))


if __name__ == "__main__":
    unittest.main()
