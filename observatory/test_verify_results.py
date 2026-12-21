"""End-to-end checks using generated tables and public identifiers only."""
import json
from pathlib import Path
import tempfile
import unittest

from . import verify_results as v


def frozen_rows():
    """Every candidate has unit error. Slots 0–3 select an updated model."""
    ref = v.read_json(v.HERE / "ranges.json")
    tables = {name: [] for name in v.TABLES + ("compute",)}
    for fold in v.FOLDS:
        for loc in v.LAYOUTS + ("Legacy",):
            for arm, cap, n in v.fits(loc):
                for i in range(8):
                    tables["compute"].append(dict(
                        fold=fold, layout=loc, name=arm, cap=cap, training_rows=n, seed=i,
                        steps=1600 + 16*i, best_step=320, selected_step=320 if i < 4 else 0,
                        seconds=cap, wall=cap+1, attempted=cap, params=28,
                        prior=1, best=.9 if i < 4 else 1.1, sha256="b"*64))
    for t in v.TASKS:
        for w in v.LAYOUTS:
            err = {m: 1. for m in v.METRICS}
            for arm in sorted(v.predictions(w)):
                tables["errors"].append(dict(task=t, layout=w, name=arm, **err,
                                             skill_pct=0, rms_ratio=0, cosine=0))
            for arm in v.TRACKED:
                for i, g in enumerate(ref["selection"][t]["group"]):
                    tables["trajectories"].append(dict(task=t, layout=w, name=arm, idx=i,
                                                        group=g, **err))
            for s in ("constant", "modal", "trace"):
                for region in ("center", "field"):
                    tables["coverage"].append(dict(task=t, layout=w, scale=s, scope=region,
                        joint_pct=50, marginal_pct=70, mean_width=1., interval_score=3.,
                        rmse=1., rmse_keep16=1., rmse_keep32=1., rmse_keep48=1.))
            for i in range(8):
                tables["diagnostics"].append(dict(task=t, layout=w, seed=i, selected=int(i<4),
                    alignment=.1, cost=.1, net=0, trained_motion_unresolved=.1, trained_spread=.3,
                    trained_gate=.4, trained_noise_gain=.6, trained_mismatch=.7))
    errors = v.index(tables["errors"], "task layout name")
    macro, extra = v.comparisons()
    intervals = dict(draws=10000, adjusted_lower=-1, one_sided_lower=-.8)
    for prefix in ("", "block_", "crossed_", "crossed_track_"):
        intervals[prefix+"lo95"] = -1.
        intervals[prefix+"hi95"] = 1.
        intervals[prefix+"lower_one_sided95"] = -.8
    for key in sorted(macro | extra):
        common = dict(zip(("layout", "arm", "comparison", "metric"), key))
        for t in v.TASKS:
            winner = min(v.controls(errors, t, *key))
            tables["contrasts"].append(dict(task=t, **common, error=1., control_error=1.,
                control=winner, gain_pct=0., n=64, blocks=18 if t=="RB" else 64,
                seed_wins=0, stable=False, **intervals))
        if key in macro:
            for w in ("family","panel"):
                tables["macro"].append(dict(weights=w, **common, n=256, families=3, panels=4,
                                             gain_pct=0., **intervals))
    return tables, ref


def write_export(root, rows, ref):
    for k, data in rows.items():
        v.table(root / (k + ".csv"), data)
    files = {p.name: v.digest(p.read_bytes()) for p in root.glob("*.csv")}
    entries = {p: "a"*64 for p in v.sealed_names()}
    entries["compute.csv"] = files["compute.csv"]
    for group in ("queries", "source"):
        entries[group+"/manifest.json"] = ref["manifests"][group]
    selection = (json.dumps(ref["selection"], sort_keys=True, indent=2)+"\n").encode()
    entries["selection.json"] = v.digest(selection)
    (root/"seal.json").write_text(json.dumps(entries), encoding="utf-8")
    pin = v.digest((root/"seal.json").read_bytes())
    files["seal.json"] = pin
    (root/"seal.pin").write_text(pin, encoding="utf-8")
    audit = dict(pin=pin, labels=ref["manifests"]["labels"],
                 scoring=v.digest((v.HERE/"score.py").read_bytes()),
                 statistics=v.digest((v.HERE/"stats.py").read_bytes()),
                 rows={k:len(rows[k]) for k in v.TABLES}, files=files)
    (root/"audit.json").write_text(json.dumps(audit), encoding="utf-8")


class VerifyExport(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, ref = frozen_rows()
            write_export(root, rows, ref)
            summary = v.audit(root, root / "checked")
            self.assertEqual(summary["primary_stable"], 0)
            self.assertEqual(summary["fit_count"], 1200)
            self.assertEqual(summary["sealed_paths"], 655)
            self.assertEqual(summary["max_abs_fallback_difference_pp"], 0.)
            self.assertEqual(len((root/"checked"/"skill_by_slot_group.csv").read_text().splitlines()), 73)
            with self.assertRaisesRegex(ValueError, "new directory"):
                v.audit(root, root / "checked")
            with self.assertRaisesRegex(ValueError, "supplied pin"):
                v.read_export(root, "1"*64)
            with (root/"errors.csv").open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                v.read_export(root)
            (root/"seal.pin").unlink()
            with self.assertRaisesRegex(ValueError, "independent seal"):
                v.read_export(root)

    def test_algebra(self):
        rows, ref = frozen_rows()
        err = v.check_errors(rows["errors"], rows["trajectories"], ref["selection"])
        row = rows["trajectories"][0]
        row["field"] = 12.
        with self.assertRaisesRegex(ValueError, "trajectory mean"):
            v.check_errors(rows["errors"], rows["trajectories"], ref["selection"])
        row = rows["contrasts"][0]
        row["gain_pct"] = -14.
        with self.assertRaisesRegex(ValueError, "contrast"):
            v.check_contrasts(rows["contrasts"], rows["macro"], err, ref["selection"])
        row["gain_pct"] = 0.
        row["stable"] = True
        with self.assertRaisesRegex(ValueError, "stability"):
            v.check_contrasts(rows["contrasts"], rows["macro"], err, ref["selection"])

    def test_grouped_diagnostics(self):
        tables, ref = frozen_rows()
        fits, groups = v.check_compute(tables["compute"])
        errors = v.index(tables["errors"], "task layout name")
        # Four selected slots gain 2 pp and four rejected updates lose 2 pp.
        for row in tables["diagnostics"]:
            row["net"] = .02 if row["seed"] < 4 else -.02
            row["alignment"] = .1 + row["net"]
        for t in v.TASKS:
            for loc in v.LAYOUTS:
                errors[t, loc, "full48"]["skill_pct"] = 1.
        summary = v.check_diagnostics(tables["diagnostics"], errors, fits)
        self.assertAlmostEqual(summary[0]["updated_skill_gain_pp"], 2.)
        self.assertAlmostEqual(summary[1]["deployed_skill_gain_pp"], 0.)
        self.assertAlmostEqual(summary[2]["deployed_skill_gain_pp"], 1.)
        self.assertGreater(groups[1]["median_steps_per_s"], groups[0]["median_steps_per_s"])
        speed = v.speed_differences(groups)
        self.assertEqual(len(speed), 150)
        self.assertAlmostEqual(speed[0]["slots_4_7_vs_0_3_speed_pct"], 100*(1688/1624 - 1))
        tables["diagnostics"][0]["selected"] = 0
        with self.assertRaisesRegex(ValueError, "decision differs"):
            v.check_diagnostics(tables["diagnostics"], errors, fits)


if __name__ == "__main__":
    unittest.main()
