"""Artificial CH receipts only. No model or case generator required."""
import io
import json
import unittest
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import blind_stats as bs
else:
    import blind_stats as bs


def pack(doc=None):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        if doc is not None:
            z.writestr("blind.json", json.dumps(doc))
    return buf.getvalue()


def receipt(field, response, view):
    def rms(a):
        return float(np.sqrt(np.mean(a)))
    thermal = dict(view=view, height=bs.HEIGHT[view], pre_only=view == "test_pre",
                   sensor_response_pair_rms=0. if view == "test_pre" else .4,
                   paired_field_signal_rms=.3, paired_response_error_rms=rms(response),
                   paired_error_mse_by_family=response.tolist())
    for name in ("id", "ood"):
        thermal[name] = dict(response_rmse=rms(response[bs.SUBSETS[name]]),
                             families=16, response_signal_rms=.3)
    return dict(error=rms(field), groups=32, physical_rmse=[rms(field)*.5], thermal=thermal,
                mse_by_group={k:[float(v)] for k, v in reversed(list(zip(bs.FAMILIES, field)))})


class BlindStatistics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.x, self.y = rng.lognormal(size=(2, 3, 32))
        self.doc = {"CH": {}}
        for view in bs.HEIGHT:
            methods = self.doc["CH"][view] = {}
            for m in ("Unified", "Blind", "Shifted", "NoGate", *bs.PAST):
                a = self.x if m == "Unified" else self.y
                b = 2*a if view == "test_pre" else a
                methods[m] = {s: receipt(b[i], .01*b[i], view) for i, s in enumerate(bs.stats.SEEDS)}

    def scores(self):
        return bs.analyze(pack(self.doc), draws=193, seed=31)

    def test_primary_and_response(self):
        rows, meta = self.scores()
        self.assertEqual(meta["status"], "complete")
        self.assertTrue(meta["primary_available"])
        row, = [r for r in rows if r["primary"]]
        self.assertEqual(row["role"], "historical_validation")
        self.assertEqual(row["reference"], "PastNP")
        self.assertEqual(row["p_centered"], row["p_holm"])
        self.assertEqual(row["groups"], 32)
        self.assertAlmostEqual(row["gain_pct"], 100*(1-np.sqrt(self.x.mean()/self.y.mean())))
        draws = np.concatenate([np.random.default_rng([31, i]).integers(16, size=(193, 16))+i*16
                                for i in range(2)], axis=1)
        ratios = 100*(1-np.sqrt(self.x[:, draws].mean((0, 2))/self.y[:, draws].mean((0, 2))))
        np.testing.assert_allclose([row["gain_lo"], row["gain_hi"]], np.percentile(ratios, [2.5, 97.5]))
        for r in rows:
            if r["role"] == "warmup_sensitivity":
                self.assertAlmostEqual(r["gain_pct"], 100*(1-1/np.sqrt(2)))
            if r["metric"] == "response":
                self.assertAlmostEqual(r["response_to_signal"], r["candidate_rmse"]/.3)
                if r["subset"] == "ood" and r["candidate"] == "Unified" and r["view"] == "test_4x":
                    self.assertEqual(r["groups"], 16)
                    self.assertAlmostEqual(r["candidate_rmse"], .1*np.sqrt(self.x[:, 16:].mean()))

    def test_partial(self):
        for v in self.doc["CH"].values():
            del v["PastNP"]
        rows, meta = self.scores()
        self.assertEqual(meta["status"], "partial")
        self.assertFalse(meta["primary_available"])
        self.assertTrue(rows)
        self.assertFalse(any(r["primary"] for r in rows))
        for blob in (pack(), pack({}), pack({"CH": {}})):
            rows, meta = bs.analyze(blob)
            self.assertEqual(rows, [])
            self.assertEqual(meta["status"], "unavailable")

    def test_rejection(self):
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            bs.analyze(pack(self.doc), "wrong")
        item = self.doc["CH"]["test_pre"]["Unified"]["13"]
        item["thermal"]["sensor_response_pair_rms"] = 1.
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.scores()
        item["thermal"]["sensor_response_pair_rms"] = 0.
        item["thermal"]["paired_error_mse_by_family"].reverse()
        with self.assertRaisesRegex(ValueError, "response diagnostics"):
            self.scores()
        item["thermal"]["paired_error_mse_by_family"].reverse()
        by = item["mse_by_group"]
        by["test-id-000"] = by.pop(bs.FAMILIES[0])
        with self.assertRaisesRegex(ValueError, "unpaired group"):
            self.scores()


if __name__ == "__main__":
    unittest.main()
