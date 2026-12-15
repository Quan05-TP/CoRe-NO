"""Synthetic frozen-score fixtures. No training data or actual runs required."""
import io
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import stress_stats as s
else:
    import stress_stats as s


def pack(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for key, body in files.items():
            z.writestr(key+".json", json.dumps(body))
    return buf.getvalue()


def pin(doc):
    return s.stats.digest(json.dumps(doc).encode())


def score(x, keys):
    means = x.mean(0)
    return dict(error=float(np.sqrt(means.mean())), groups=len(keys),
                physical_rmse=(np.sqrt(means)*np.arange(2, 2+len(means))).tolist(),
                mse_by_group=dict(reversed(list(zip(keys, x.tolist())))))


class StressStats(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(s.AIR, {"AR":9, "AA":8, "AG":12})
        patcher.start()
        self.addCleanup(patcher.stop)
        rng = np.random.default_rng(380)
        design = {"seeds":[13, 29, 47]}
        frozen = dict(design=pin(design), models={
            f"{t}-{seed}":{} for t in (*s.AIR, "CH") for seed in s.stats.SEEDS})
        provenance = dict(smoke=False, evaluation_only=True, family_records=dict.fromkeys(s.FAMILIES))
        shared = dict(design=design, freeze=frozen, blind_provenance=provenance)
        prior, data = {}, {}
        self.inputs = {}
        for task in (*s.AIR, "CH"):
            air = task in s.AIR
            keys = sorted(map(str,range(s.AIR[task]))) if air else s.FAMILIES
            k = 4 if air else 1
            prior[task], data[task] = {}, {}
            for view in (["test"] if air else s.CH):
                a, b = rng.lognormal(size=(2, 3, len(keys), k))
                self.inputs[task,view] = a,b
                methods = {}
                for m in s.METHODS + (s.PANELS if air else s.HISTORICAL):
                    values = a if m in ("Unified", "CorrectedOnly") else b
                    methods[m] = {seed:score(values[i], keys) for i, seed in enumerate(s.stats.SEEDS)}
                data[task][view] = methods
                # The CH reference is a different spatial extent.
                prior[task][view] = {"Unified":{seed:score(a[i] if air else a[i]*2,keys)
                                              for i,seed in enumerate(s.stats.SEEDS)}}
        self.unified = pack(dict(**shared, blind={"CH":prior.pop("CH")}, scores=prior))
        protocol = dict(unified=s.stats.digest(self.unified), freeze=pin(frozen),
                        splits=[*s.AIR, "CH"], slab=[.375,.625],
                        source={"stress_run.py":"a"*64, "stress.py":"b"*64})
        self.extra = dict(**shared, stress_design=protocol, stress=data)

    def run_case(self):
        extra = pack(self.extra)
        return s.analyze(self.unified, extra, s.stats.digest(self.unified),
                         s.stats.digest(extra), draws=319, seed=54)

    def test_intervals_and_weights(self):
        rows, audit = self.run_case()
        self.assertEqual(audit["rows"], 3*3*14 + 3*3*16)
        self.assertTrue(all(row["p_holm"] >= row["p_centered"] for row in rows))
        self.assertTrue(any(row["candidate"]=="CorrectedOnly" and row["reference"]=="AnchorOnly"
                            for row in rows))
        for task, view in (("CH","test_4x"), ("AR","test")):
            a,b = self.inputs[task,view]
            if task == "CH":
                indices = np.concatenate([
                    np.random.default_rng([54,j]).integers(16,size=(319,16))+16*j
                    for j in range(2)],1)
            else:
                indices = np.random.default_rng([54, s.stats.TASKS.index(task),0]).integers(
                    len(a[0]), size=(319,len(a[0])))
            for rec in rows:
                if (rec["task"],rec["view"],rec["reference"]) != (task,view,"Equal"):
                    continue
                channel = {"overall":slice(None), "uvp":slice(3), "nu_t":slice(3,4)}[rec["metric"]]
                groups = {"all":slice(None),"id":slice(16),"ood":slice(16,32)}[rec["subset"]]
                x,y = a[:,groups,channel],b[:,groups,channel]
                self.assertEqual(rec["groups"], x.shape[1])
                self.assertAlmostEqual(rec["gain_pct"], 100*(1-np.sqrt(x.mean()/y.mean())))
                self.assertAlmostEqual(rec["gain_13_pct"], 100*(1-np.sqrt(x[0].mean()/y[0].mean())))
                ids = indices[:,groups]
                gains = 100*(1-np.sqrt(a[:,ids,channel].mean((0,2,3))/b[:,ids,channel].mean((0,2,3))))
                np.testing.assert_allclose([rec["gain_lo"],rec["gain_hi"]],np.percentile(gains,[2.5,97.5]))

    def test_invalid_hash_and_freeze(self):
        with self.assertRaisesRegex(ValueError,"unified ZIP"):
            s.analyze(self.unified,b"","bad","bad")
        with self.assertRaisesRegex(ValueError,"stress ZIP"):
            s.analyze(self.unified,b"",s.stats.digest(self.unified),"bad")
        self.extra["stress_design"]["slab"] = [0.,1.]
        with self.assertRaisesRegex(ValueError,"spatial protocol"):
            self.run_case()
        self.extra["freeze"]["design"] = "different"
        with self.assertRaisesRegex(ValueError,"different freeze"):
            self.run_case()

    def test_new_grid_groups_and_scales(self):
        block = self.extra["stress"]["CH"]["test_2x"]["Half"]["13"]
        block["physical_rmse"][0] *= 2
        with self.assertRaisesRegex(ValueError,"physical unit"):
            self.run_case()
        block["physical_rmse"][0] /= 2
        by = block["mse_by_group"]
        by["old-test"] = by.pop(s.FAMILIES[0])
        with self.assertRaisesRegex(ValueError,"unpaired group"):
            self.run_case()

    def test_core_groups_and_methods(self):
        base = self.extra["stress"]["AR"]["test"]
        base["Unified"]["47"] = base["Unified"]["29"]
        with self.assertRaisesRegex(ValueError,"replay mismatch"):
            self.run_case()
        del base["Blind"]
        with self.assertRaisesRegex(ValueError,"missing stress arms"):
            self.run_case()


if __name__ == "__main__":
    unittest.main()
