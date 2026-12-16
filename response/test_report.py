"""Synthetic receipts for report generation without loading model or data files."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .plans import row
from .report import _bootstrap, _holm, generate, validation


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out/"done").mkdir()
        (self.out/"scored").mkdir()

    def put(self, arm, seed, shift=0., scored=True, task="HX", **extra):
        r = row(task, arm, seed, **extra)
        meta = {k:r[k] for k in ("id", "model", "track", "task", "seed")}
        meta.update(sha256="weights-"+r["id"],
                    spec_sha256=hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest())
        by = {t:dict(n=4, K0=2+shift, K16=1+shift) for t in r["domains"]}
        done = dict(**meta, budget=r["budget"], steps=8, updates=8, best_step=4,
                    setup_seconds=1., seconds=r["seconds"]+.5, cap_seconds=r["seconds"],
                    overrun_seconds=.5, checks=5, requested_checks=5, params=111,
                    peak_bytes=None, val_K0=2+shift, val_K16=1+shift, by_domain=by)
        filename = r["id"]+".json"
        (self.out/"done"/filename).write_text(json.dumps(done))
        if scored:
            panels = []
            for t in r["targets"]:
                for supp in ([0,16,64] if r["track"]=="transfer" else [0]):
                    for view in (["K0","K16","K16_shuffle"] if t=="CY" else ["K0"]):
                        groups = [dict(group="b", n=5, points=30, rmse=3+shift),
                                  dict(group="a", n=1, points=6, rmse=1+shift)]
                        if arm!="Response":
                            groups.reverse()
                        panels.append(dict(task=t, support=supp, view=view, k=0 if view=="K0" else 16,
                                           layer="main", n_groups=2, n_objects=6, rmse=2+shift,
                                           groups=groups))
            score = dict(**meta, freeze_sha256="freeze", panels=panels)
            (self.out/"scored"/filename).write_text(json.dumps(score))
        return r

    def test_frozen_transfer_means_bootstrap_and_unique_cost(self):
        rows = [self.put(a, s, .5 if a=="NoTrend" else 0., task="CY",
                         track="transfer", domains=["HX"]) for s in (7,13,29)
                for a in ("NoTrend","Response")]
        report = generate(rows, self.out)
        self.assertEqual(len(report["summary"]), 18)
        self.assertEqual(len(report["comparisons"]), 9)
        self.assertEqual(len(report["costs"]), 6)
        for c in report["comparisons"]:
            self.assertEqual(c["delta"], -.5)
            self.assertEqual(c["arm"], "NoTrend")
            self.assertEqual(c["family_size"], 9)
            self.assertEqual(c["p_seed"], .25)
            self.assertEqual(c["p_holm"], 1.)
            self.assertEqual(c["exploratory"], c["view"]=="K16_shuffle")
            for kind in ("group","seed","crossed"):
                self.assertEqual(c[kind+"_lo"], -.5)
                self.assertEqual(c[kind+"_hi"], -.5)
        folder = self.out/"report"
        with (folder/"summary.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))),18)
        self.assertIn("3.00 seconds", (folder/"summary.md").read_text())

    def test_validation_never_requires_frozen_receipts(self):
        rows = [self.put("Response",13,scored=False),self.put("TNP",13,.75,scored=False)]
        report = validation(rows,self.out)
        self.assertEqual({p["view"] for p in report["comparisons"]},{"K0","K16"})
        for p in report["comparisons"]:
            self.assertTrue(p["exploratory"])
            self.assertEqual(p["delta"], -.75)
            self.assertNotIn("seed_lo",p)
            self.assertNotIn("group_lo",p)
        self.assertTrue((self.out/"report"/"validation.md").exists())
        self.assertFalse((self.out/"report"/"summary.md").exists())
        with self.assertRaises(FileNotFoundError):
            generate(rows,self.out)

    def test_unpaired_smoke_and_missing_seed_do_not_compare(self):
        a = self.put("Response",7)
        b = self.put("TNP",13)
        for rows in ([a],[b],[a,b],[a,b,self.put("TNP",7)]):
            cmp = generate(rows,self.out)["comparisons"][0]
            self.assertEqual(cmp["status"],"unpaired")
            self.assertNotIn("delta",cmp)
            self.assertTrue(cmp["reason"])

    def test_rejects_group_drift_and_duplicate_groups(self):
        a, b = self.put("Response",7), self.put("PairAttention",7)
        file = self.out/"scored"/(b["id"]+".json")
        obj = json.loads(file.read_text())
        groups = obj["panels"][0]["groups"]
        groups[0]["points"] += 1
        file.write_text(json.dumps(obj))
        cmp = generate([a,b],self.out)["comparisons"][0]
        self.assertEqual(cmp["status"], "unpaired")
        self.assertIn("groups",cmp["reason"])
        groups[0]["group"] = groups[1]["group"]
        file.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,"group"):
            generate([a,b],self.out)

    def test_rejects_incomplete_and_mixed_receipts(self):
        a, b = self.put("Response",7,task="CY"), self.put("TNP",7,task="CY")
        file = self.out/"scored"/(a["id"]+".json")
        obj = json.loads(file.read_text())
        obj["freeze_sha256"] = "mismatch"
        file.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,"receipt"):
            generate([a,b],self.out)
        obj["panels"].pop()
        file.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,"view"):
            generate([a],self.out)
        with self.assertRaisesRegex(ValueError,"receipt"):
            validation([dict(a,lr=1.)],self.out)

    def test_crossed_variation_and_holm(self):
        result = _bootstrap(np.array([[1.,3.,8.],[3.,5.,9.]]), True)
        for name in ("group","seed","crossed"):
            self.assertLess(result[name+"_lo"],result[name+"_hi"])
        pairs = [{"p_seed":.01},{"p_seed":.005},{"p_seed":.15},{}]
        _holm(pairs)
        self.assertEqual([p["p_holm"] for p in pairs[:3]],[.02,.015,.15])


if __name__ == "__main__":
    unittest.main()
