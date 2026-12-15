"""Analyze the frozen guard on a second CH cohort and replayed airfoils.

Primary endpoint: Guarded against Direct on full base-resolution CH field
error, across 16 ID and 16 OOD families. Other tests are exploratory.
The analysis uses only score receipts, with no training imports.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import blind_stats, stats
else:
    import blind_stats
    import stats


AIR = {"AR":496, "AA":196, "AG":511}
HEIGHT = {"test":32, "test_2x":64, "test_4x":128, "center":32}
BASE = ("Unified", "Blind", "Direct", "Anchor", "Clipped", "DriverGate", "Guarded")
FAMILIES = [f"test-{label}-blind-{offset+i}"
            for label, offset in (("id",9615000), ("ood",9625000)) for i in range(16)]
SUBSETS = {"all":slice(None), "id":slice(0,16), "ood":slice(16,32)}


def _read(unified, guard):
    with ZipFile(io.BytesIO(unified)) as a, ZipFile(io.BytesIO(guard)) as b:
        shared = {}
        for name in ("freeze", "design"):
            raw = stats.member(a, name+".json")
            stats.check(raw == stats.member(b, name+".json"), "different "+name)
            shared[name] = stats.digest(raw)
        extra = stats.member(b, "guard_design.json")
        spec = stats.decode(extra)
        frozen = stats.decode(stats.member(b, "freeze.json"))
        design = stats.decode(stats.member(b, "design.json"))
        stats.check(frozen["design"] == shared["design"] and spec["freeze"] == shared["freeze"]
                    and spec["unified"] == stats.digest(unified), "invalid guard archive links")
        stats.check(tuple(map(str, design["seeds"])) == stats.SEEDS and
                    all(t+"-"+s in frozen["models"] for t in (*AIR, "CH") for s in stats.SEEDS),
                    "invalid frozen model roster")
        # The family order is essential for pairing command differences in
        # the thermal diagnostic, which contains no explicit family keys.
        provenance = stats.member(b, "blind_provenance.json")
        info = stats.decode(provenance)
        family = info["family_records"]
        stats.check(info["task"] == "CH" and info["evaluation_only"] and not info["smoke"]
                    and info["initial_families"] == 32 and list(family) == FAMILIES
                    and all(family[k]["seed"] == int(k.split("-")[-1])
                            and 0 <= family[k]["heat_error"] < 1.e-10 for k in FAMILIES),
                    "invalid new CH family roster")
        if "blind_provenance.json" in a.namelist():
            prior = stats.decode(stats.member(a, "blind_provenance.json"))["family_records"]
            old_seeds = {v["seed"] for v in prior.values()}
            stats.check(not (prior.keys() & family.keys()) and
                        all(v["seed"] not in old_seeds for v in family.values()),
                        "CH evaluation overlaps previous cohort")
        data = stats.decode(stats.member(b, "guard.json"))
        old = stats.decode(stats.member(a, "scores.json"))
        stats.check(set(data) == set(AIR) | {"CH"}, "unexpected guard tasks")
        pins = dict(design_sha256=shared["design"], freeze_sha256=shared["freeze"],
                    guard_design_sha256=stats.digest(extra), provenance_sha256=stats.digest(provenance))
    return old, data, pins


def _fields(blocks, keys, scale):
    stats.check(set(blocks) == set(stats.SEEDS), "unpaired seeds")
    return np.stack([stats.read_score(blocks[s], keys, scale) for s in stats.SEEDS])


def _reference(task, baseline):
    # The old CH scores serve solely to verify the same training scales.
    blocks = baseline["test"]["Unified"]
    keys = sorted(blocks["13"]["mse_by_group"])
    if task == "CH":
        stats.check(set(keys).isdisjoint(FAMILIES), "CH overlaps old test set")
    else:
        stats.check(len(keys) == AIR[task], "airfoil size mismatch")
    energies = _fields(blocks, keys, None).mean((0,1))
    physical = np.asarray([blocks[s]["physical_rmse"] for s in stats.SEEDS])
    stats.check(len(energies) == (1 if task == "CH" else 4) and (energies > 0).all(),
                "unexpected channels")
    units = np.sqrt(np.mean(physical**2, axis=0)/energies)
    stats.check((units > 0).all() and np.isfinite(units).all(), "invalid units")
    return keys, units, _fields(blocks, keys, units)


def _measure(task, view, methods, baseline):
    air = task in AIR
    refs = (*BASE, *(("Augmented", "Lift") if air else blind_stats.PAST))
    stats.check(set(refs) <= set(methods), "missing guard arms: "+str(sorted(set(refs)-set(methods))))
    original, units, earlier = baseline
    keys = original if air else FAMILIES
    fields = {m:_fields(methods[m], keys, units) for m in refs}
    checks = dict(groups=len(keys), scales=units.tolist(), methods=list(refs))
    signal = None
    if air:
        changed = np.abs(fields["Unified"]-earlier)
        checks["max_abs_unified_mse_change"] = float(changed.max())
        stats.check(np.allclose(fields["Unified"], earlier, rtol=2.e-5, atol=1.e-10),
                    "airfoil replay changed "+task)
        metrics = {"overall":{m:v.mean(-1) for m,v in fields.items()},
                   "uvp":{m:v[...,:3].mean(-1) for m,v in fields.items()},
                   "nu_t":{m:v[...,3] for m,v in fields.items()}}
    else:
        checks.update(height=HEIGHT[view], center_only=view=="center")
        metrics = {"field":{m:v[...,0] for m,v in fields.items()}}
        if view != "center":
            responses = {}
            for m in refs:
                paired = []
                for s in stats.SEEDS:
                    # Reuse only diagnostic arithmetic, never the first cohort IDs.
                    values, ref = blind_stats._response(view, methods[m][s]["thermal"])
                    if signal is None:
                        signal = ref
                    stats.check(np.allclose(signal, ref, rtol=2.e-6, atol=1.e-14),
                                "changed command-response target")
                    paired.append(values)
                responses[m] = np.stack(paired)
            metrics["response"] = responses
    return metrics, signal, checks


def _compare(task, view, metric, losses, signal, draws, seed):
    ids = {k:i for i,k in enumerate(losses)}
    mean = np.stack([a.mean(0) for a in losses.values()], axis=1)
    if task == "CH":
        # Reuse the exact same family draws across resolutions and outcomes.
        bs = {k:stats.paired_draws(mean[SUBSETS[k]], draws, [seed, j])
              for j,k in enumerate(("id", "ood"))}
        bs["all"] = (bs["id"]+bs["ood"])/2
        subsets = SUBSETS
    else:
        bs = {"all":stats.paired_draws(mean, draws, [seed, stats.TASKS.index(task), 0])}
        subsets = {"all":slice(None)}
    for j,(sub,sl) in enumerate(subsets.items()):
        a = losses["Guarded"][:,sl]
        for name in ids:
            if name == "Guarded":
                continue
            b = losses[name][:,sl]
            x = stats.contrast(a, b, bs[sub][:,ids["Guarded"]], bs[sub][:,ids[name]])
            primary = (task, view, sub, metric, name) == ("CH", "test", "all", "field", "Direct")
            sig = signal[j] if metric == "response" else None
            yield dict(task=task, view=view, subset=sub, metric=metric, primary=primary,
                       candidate="Guarded", reference=name,
                       region=("nonwall_core" if task in AIR else
                               "unobserved_center_quarter" if view=="center" else "full_field"),
                       signal_rmse=sig, response_to_signal=x["candidate_rmse"]/sig if sig else None,
                       ref_response_to_signal=x["reference_rmse"]/sig if sig else None,
                       equal_mse_all_seeds=int(np.all(a==b, axis=0).sum()), **x)


def analyze(unified, guard, unified_sha256, guard_sha256, draws=10000, seed=20261215):
    stats.check(draws >= 2 and seed >= 0, "invalid bootstrap settings")
    stats.check(stats.digest(unified) == unified_sha256.lower(), "unified ZIP hash mismatch")
    stats.check(stats.digest(guard) == guard_sha256.lower(), "guard ZIP hash mismatch")
    old, data, pins = _read(unified, guard)
    rows, checks = [], {}
    for task in ("CH", *AIR):
        baseline = _reference(task, old[task])
        views = tuple(HEIGHT) if task == "CH" else ("test",)
        stats.check(set(data[task]) == set(views), "incorrect views for "+task)
        for view in views:
            metrics, signal, detail = _measure(task, view, data[task][view], baseline)
            checks[task+"/"+view] = detail
            for metric, losses in metrics.items():
                rows.extend(_compare(task, view, metric, losses, signal, draws, seed))
    primary = [r for r in rows if r["primary"]]
    stats.check(len(primary) == 1, "expected exactly one primary contrast")
    exploratory = [r for r in rows if not r["primary"]]
    stats.holm(primary, 1)
    stats.holm(exploratory, len(exploratory))
    audit = dict(unified_sha256=unified_sha256.lower(), guard_sha256=guard_sha256.lower(),
                 **pins, checks=checks, draws=draws, seeds=list(stats.SEEDS), bootstrap_seed=seed,
                 rows=len(rows), exploratory_tests=len(exploratory),
                 primary="Guarded vs Direct on CH test, full field, 32 fresh families, pooled NRMSE.",
                 interval="95% percentile bootstrap of paired groups, conditional on the three fixed fits. "
                          "Each CH draw keeps 16 ID and 16 OOD families.",
                 p_values="Centered two-sided paired MSE bootstrap. Holm over exploratory tests "
                          "separately from the primary test.",
                 note="Positive gains favor Guarded. Field units are training SDs. Command-response "
                      "RMSE uses physical units. Response-to-signal above one loses to zero change. "
                      "Matching losses alone do not prove matching predictions.",
                 scope="New CH initial and command seeds from the same simulator. Grid views share cases. "
                       "Airfoil protocols reuse historical cases and overlap across splits.")
    return rows, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("unified", type=Path)
    p.add_argument("guard", type=Path)
    p.add_argument("--unified-sha256", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    rows, audit = analyze(args.unified.read_bytes(), args.guard.read_bytes(),
                          args.unified_sha256, args.sha256, args.draws, args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"guard_comparisons.csv").open("w", encoding="utf8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    (args.out/"guard_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf8")
    r, = [v for v in rows if v["primary"]]
    print(len(rows), "contrasts. Primary gain (%), 95% interval:",
          r["gain_pct"], r["gain_lo"], r["gain_hi"])


if __name__ == "__main__":
    main()
