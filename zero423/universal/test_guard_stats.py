"""Synthetic score receipts for the second-cohort guard analysis."""
import io
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import guard_stats as g
else:
    import guard_stats as g


def pack(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, doc in files.items():
            z.writestr(name+".json", json.dumps(doc))
    return buf.getvalue()


def pin(obj):
    return g.stats.digest(json.dumps(obj).encode())


def score(x, keys, view=None):
    means = x.mean(0)
    r = dict(error=float(np.sqrt(means.mean())), groups=len(keys),
             physical_rmse=(np.sqrt(means)*np.arange(2, 2+len(means))).tolist(),
             mse_by_group=dict(reversed(list(zip(keys, x.tolist())))))
    if view is not None and view != "center":
        v = x[:,0]*.04
        thermal = dict(view=view, height=g.HEIGHT[view], pre_only=False,
                       paired_error_mse_by_family=v.tolist(), paired_field_signal_rms=.5,
                       paired_response_error_rms=float(np.sqrt(v.mean())))
        for name in ("id", "ood"):
            thermal[name] = dict(families=16, response_rmse=float(np.sqrt(v[g.SUBSETS[name]].mean())),
                                 response_signal_rms=.5)
        r["thermal"] = thermal
    return r


class GuardStatistics(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(g.AIR, {"AR":9, "AA":8, "AG":12})
        patcher.start()
        self.addCleanup(patcher.stop)
        rng = np.random.default_rng(2026)
        design = {"seeds":[13,29,47]}
        freeze = dict(design=pin(design),
                      models={t+"-"+s:{} for t in (*g.AIR, "CH") for s in g.stats.SEEDS})
        provenance = dict(task="CH", evaluation_only=True, smoke=False, initial_families=32,
                          family_records={k:dict(seed=int(k.split("-")[-1]), heat_error=1.e-13)
                                          for k in g.FAMILIES})
        old, data = {}, {}
        self.inputs = {}
        for task in (*g.AIR, "CH"):
            air = task in g.AIR
            keys = sorted(map(str,range(g.AIR[task]))) if air else g.FAMILIES
            data[task] = {}
            for view in (["test"] if air else g.HEIGHT):
                a,b = rng.lognormal(size=(2,3,len(keys),4 if air else 1))
                self.inputs[task,view] = a,b
                methods = {}
                for m in (*g.BASE, *(("Augmented","Lift") if air else g.blind_stats.PAST)):
                    x = a if m == "Guarded" else b
                    methods[m] = {s:score(x[i], keys, None if air else view)
                                  for i,s in enumerate(g.stats.SEEDS)}
                data[task][view] = methods
                if view == "test":
                    original = keys if air else [f"old-{i}" for i in range(32)]
                    old[task] = {"test":{"Unified":{s:score(b[i],original)
                                                     for i,s in enumerate(g.stats.SEEDS)}}}
        self.unified = pack(dict(design=design, freeze=freeze, scores=old,
                                 blind_provenance=dict(family_records={"old-1":{"seed":9415000}})))
        spec = dict(unified=g.stats.digest(self.unified),freeze=pin(freeze))
        self.new = dict(design=design,freeze=freeze,guard=data,guard_design=spec,
                        blind_provenance=provenance)

    def run_case(self):
        v = pack(self.new)
        return g.analyze(self.unified, v, g.stats.digest(self.unified), g.stats.digest(v),
                         draws=425, seed=82)

    def test_primary_bootstrap_and_response(self):
        rows, meta = self.run_case()
        self.assertEqual(len(rows), 3*3*8+3*7*10)
        self.assertEqual(meta["exploratory_tests"], len(rows)-1)
        primary, = [r for r in rows if r["primary"]]
        self.assertEqual([primary[k] for k in ("task","view","metric","subset","candidate","reference")],
                         ["CH","test","field","all","Guarded","Direct"])
        self.assertEqual(primary["p_holm"],primary["p_centered"])
        a,b = self.inputs["CH","test"]
        self.assertAlmostEqual(primary["gain_pct"],100*(1-np.sqrt(a.mean()/b.mean())))
        ii = np.concatenate([np.random.default_rng([82,j]).integers(16,size=(425,16))+16*j
                             for j in range(2)],axis=1)
        gains = 100*(1-np.sqrt(a[:,ii].mean((0,2,3))/b[:,ii].mean((0,2,3))))
        np.testing.assert_allclose([primary["gain_lo"],primary["gain_hi"]],
                                   np.percentile(gains,[2.5,97.5]))
        for r in rows:
            x,y = self.inputs[r["task"],r["view"]]
            idx = g.SUBSETS[r["subset"]]
            ch = {"uvp":slice(3),"nu_t":slice(3,4)}.get(r["metric"],slice(None))
            self.assertAlmostEqual(r["gain_pct"],100*(1-np.sqrt(x[:,idx,ch].mean()/y[:,idx,ch].mean())))
            if r["metric"]=="response":
                self.assertNotEqual(r["view"], "center")
                self.assertAlmostEqual(r["response_to_signal"],.4*np.sqrt(x[:,idx].mean()))
            if r["view"] == "center":
                self.assertEqual(r["region"], "unobserved_center_quarter")

    def test_family_verification(self):
        info = self.new["blind_provenance"]
        info["family_records"][g.FAMILIES[0]]["seed"] = 9415000
        with self.assertRaisesRegex(ValueError,"CH family"):
            self.run_case()
        info["family_records"][g.FAMILIES[0]]["seed"] = 9615000
        by = self.new["guard"]["CH"]["center"]["Blind"]["13"]["mse_by_group"]
        by["test-id-blind-9415000"] = by.pop(g.FAMILIES[0])
        with self.assertRaisesRegex(ValueError,"unpaired group"):
            self.run_case()

    def test_guard_and_archive_pins(self):
        with self.assertRaisesRegex(ValueError, "guard ZIP"):
            g.analyze(self.unified,b"",g.stats.digest(self.unified),"bad")
        self.new["guard_design"]["unified"] = "bad"
        with self.assertRaisesRegex(ValueError, "archive links"):
            self.run_case()
        self.new["design"]["seeds"] = []
        with self.assertRaisesRegex(ValueError, "different design"):
            self.run_case()

    def test_thermal_and_air_replay(self):
        entry = self.new["guard"]["CH"]["test_4x"]["Guarded"]["47"]["thermal"]
        entry["paired_error_mse_by_family"].reverse()
        with self.assertRaisesRegex(ValueError, "response diagnostics"):
            self.run_case()
        entry["paired_error_mse_by_family"].reverse()
        replay = self.new["guard"]["AR"]["test"]["Unified"]
        replay["29"] = replay["13"]
        with self.assertRaisesRegex(ValueError, "replay changed"):
            self.run_case()


if __name__ == "__main__":
    unittest.main()
