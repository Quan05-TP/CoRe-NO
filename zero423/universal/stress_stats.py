"""Exploratory paired analysis of frozen response ablations.

The three airfoil experiments use the original complete cores. CH scores only
the central uninstrumented quarter of the 32 independently generated families.
Repeated grid views and model seeds do not create extra bootstrap units.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import stats
else:
    import stats


AIR = {"AR": 496, "AA": 196, "AG": 511}
CH = {"test": 32, "test_2x": 64, "test_4x": 128}
METHODS = ("Unified", "DropCorrection", "DropDirect", "DropKernel", "Blind", "Equal",
           "RidgeOnly", "AnchorOnly", "CorrectedOnly", "Half", "Noise", "Expected")
HISTORICAL = ("PastNP", "PastCF", "PastP", "PastS")
PANELS = ("Augmented", "Lift")
FAMILIES = [f"test-{kind}-blind-{start+j}"
            for kind, start in (("id", 9415000), ("ood", 9425000)) for j in range(16)]


def _load(unified, stress):
    with ZipFile(io.BytesIO(unified)) as a, ZipFile(io.BytesIO(stress)) as b:
        shared = {}
        for key in ("design", "freeze"):
            raw = stats.member(a, key+".json")
            stats.check(stats.member(b, key+".json") == raw, "different "+key)
            shared[key] = raw
        design, frozen = map(stats.decode, (shared["design"], shared["freeze"]))
        stats.check(tuple(map(str, design["seeds"])) == stats.SEEDS
                    and frozen["design"] == stats.digest(shared["design"]),
                    "invalid seed or design receipt")
        stats.check(all(f"{task}-{s}" in frozen["models"] for task in (*AIR, "CH")
                        for s in stats.SEEDS), "missing frozen model")
        extra = stats.member(b, "stress_design.json")
        protocol = stats.decode(extra)
        stats.check(protocol["freeze"] == stats.digest(shared["freeze"])
                    and protocol["unified"] == stats.digest(unified),
                    "stress design does not reference the supplied archive")
        stats.check(set(protocol["splits"]) == set(AIR) | {"CH"}
                    and protocol["slab"] == [.375, .625], "unexpected spatial protocol")
        stats.check({"stress.py", "stress_run.py"} <= set(protocol["source"])
                    and all(len(v) == 64 and all(c in "abcdef0123456789" for c in v)
                            for v in protocol["source"].values()), "invalid stress source pins")
        provenance = stats.member(a, "blind_provenance.json")
        stats.check(provenance == stats.member(b, "blind_provenance.json"),
                    "CH provenance mismatch")
        info = stats.decode(provenance)
        stats.check(not info["smoke"] and info["evaluation_only"]
                    and sorted(info["family_records"]) == FAMILIES, "wrong CH generation metadata")
        signatures = {k+"_sha256": stats.digest(raw) for k, raw in shared.items()}
        signatures["stress_design_sha256"] = stats.digest(extra)
        signatures["stress_sources"] = protocol["source"]
        signatures["blind_provenance_sha256"] = stats.digest(provenance)
        baseline = stats.decode(stats.member(a, "scores.json"))
        blind = stats.decode(stats.member(a, "blind.json"))
        prior = {t: baseline[t] for t in AIR}
        prior["CH"] = blind["CH"]
        data = stats.decode(stats.member(b, "stress.json"))
        stats.check(set(data) == set(prior), "wrong stress protocols")
    return prior, data, signatures


def _scores(blocks, groups, units):
    stats.check(set(blocks) == set(stats.SEEDS), "unmatched paired seeds")
    return np.stack([stats.read_score(blocks[s], groups, units) for s in stats.SEEDS])


def _validate(task, view, baseline, methods, previous):
    """Verify all seeds, group identities, field scale and unchanged AR/AA/AG score."""
    air = task in AIR
    expected = METHODS + (PANELS if air else HISTORICAL)
    stats.check(set(expected) <= set(methods),
                "missing stress arms: "+str(sorted(set(expected)-set(methods))))
    original = baseline["Unified"]
    groups = sorted(original["13"]["mse_by_group"])
    if air:
        stats.check(len(groups) == AIR[task], "wrong core group count")
    else:
        stats.check(groups == FAMILIES, "wrong CH blind families")
    x = _scores(original, groups, None)
    energy = x.mean((0, 1))
    stats.check(x.shape[2] == (4 if air else 1) and (energy > 0).all(), "invalid channel scale")
    physical = np.asarray([original[s]["physical_rmse"] for s in stats.SEEDS], float)
    units = np.sqrt((physical**2).mean(0)/energy)
    stats.check(np.isfinite(units).all() and (units > 0).all(), "invalid physical units")
    if previous is not None:
        stats.check(np.allclose(previous, units, rtol=2e-5, atol=1e-12), "scale changed across grids")
    x = _scores(original, groups, units)
    # Compute every arm in the same, lexicographically sorted ID order.
    values = {m:_scores(methods[m], groups, units) for m in sorted(methods)}
    detail = dict(groups=len(groups), scale=units.tolist(),
                  identified_methods=list(values), view=view)
    if air:
        abs_diff = np.abs(x-values["Unified"])
        detail["max_abs_mse_difference"] = float(abs_diff.max())
        detail["max_rel_mse_difference"] = float(np.max(abs_diff/np.maximum(x, 1e-12)))
        stats.check(np.allclose(x, values["Unified"], rtol=2e-5, atol=1e-10),
                    task+" Unified complete-core replay mismatch")
    else:
        # Baseline scores span the full field. Reuse only normalization and IDs.
        detail.update(height=CH[view], center_nodes=CH[view]**2//2, id=16, ood=16)
        for m in HISTORICAL:
            if m in baseline:
                _scores(baseline[m], groups, units)
    return values, units, detail


def _contrasts(task, view, values, draws, seed):
    air = task in AIR
    targets = [("Unified", m) for m in values if m != "Unified"]
    targets.append(("CorrectedOnly", "AnchorOnly"))
    cols = {m:i for i, m in enumerate(values)}
    grouped = np.stack(list(values.values()), axis=-1)  # seed, group, channel, method
    metrics = {"overall":grouped.mean(2)}
    if air:
        metrics.update(uvp=grouped[:, :, :3].mean(2), nu_t=grouped[:, :, 3])
    for metric, loss in metrics.items():
        mean = loss.mean(0)
        subsets = {"all":slice(None)}
        if air:
            bs = {"all":stats.paired_draws(mean, draws, [seed, stats.TASKS.index(task), 0])}
        else:
            # Same draws across all CH views, maintaining the 16/16 design.
            subsets.update(id=slice(0,16), ood=slice(16,32))
            bs = {label:stats.paired_draws(mean[subsets[label]], draws, [seed, j])
                  for j, label in enumerate(("id", "ood"))}
            bs["all"] = .5*(bs["id"]+bs["ood"])
        for sub, section in subsets.items():
            for left, right in targets:
                i, j = cols[left], cols[right]
                res = stats.contrast(loss[:, section, i], loss[:, section, j],
                                     bs[sub][:, i], bs[sub][:, j])
                x, y = res["candidate_rmse"], res["reference_rmse"]
                yield dict(task=task, view=view, subset=sub, metric=metric,
                           region="full_core" if air else "unobserved_center_quarter",
                           candidate=left, reference=right,
                           ref_increase_pct=100*(y/x-1) if x > 0 else None, **res)


def analyze(unified, stress, unified_sha256, stress_sha256, draws=10000, seed=20261215):
    """Verify the archives and return anonymous comparison rows and audit metadata."""
    stats.check(draws >= 2 and seed >= 0, "invalid bootstrap settings")
    stats.check(stats.digest(unified) == unified_sha256.lower(), "unified ZIP hash mismatch")
    stats.check(stats.digest(stress) == stress_sha256.lower(), "stress ZIP hash mismatch")
    prior, data, pins = _load(unified, stress)
    rows, checks = [], {}
    for task in (*AIR, "CH"):
        views = ("test",) if task in AIR else tuple(CH)
        stats.check(set(views) == set(data[task]), "unexpected views for "+task)
        scale = None
        for view in views:
            values, scale, detail = _validate(task, view, prior[task][view],
                                               data[task][view], scale)
            checks[task+"/"+view] = detail
            rows.extend(_contrasts(task, view, values, draws, seed))
    stats.holm(rows, len(rows))
    audit = dict(unified_sha256=unified_sha256.lower(), stress_sha256=stress_sha256.lower(),
                 **pins, checks=checks, draws=draws, bootstrap_seed=seed, rows=len(rows),
                 seeds=list(stats.SEEDS), exploratory=True,
                 unit="Pooled training-standardized RMSE. One paired group resample per draw. "
                      "All CH draws preserve 16 ID and 16 OOD families. Grids share the same draws.",
                 columns="gain_pct is positive for a better candidate. ref_increase_pct divides "
                         "the difference in RMSE by the candidate RMSE.",
                 interval="95% paired group percentile, conditional on the three fixed fits.",
                 tests="Exploratory centered two-sided paired MSE bootstrap with Holm over all rows.",
                 limits=["Frozen replacements change inputs or mixture terms without relearning.",
                         "Noise uses one deterministic realization. It does not measure a sensor distribution.",
                         "Original CH full-field scores only verify scale and group IDs.",
                         "Some airfoil splits reuse cases. Grid views reuse CH trajectories."])
    return rows, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("unified", type=Path)
    p.add_argument("stress", type=Path)
    p.add_argument("--unified-sha256", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    rows, audit = analyze(args.unified.read_bytes(), args.stress.read_bytes(),
                          args.unified_sha256, args.sha256, args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"stress_comparisons.csv").open("w", encoding="utf8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    (args.out/"stress_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf8")
    print(len(rows), "exploratory paired comparisons")


if __name__ == "__main__":
    main()
