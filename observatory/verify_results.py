"""Independent standard-library checks for an exported H10 score directory.

Run from the repository root
    python -B -m observatory.verify_results ../outputs/H10 ../outputs/H10_verified

Use --pin with a separately recorded SHA-256 if seal.pin is absent. No target
fields, model files or machine-learning packages are needed. The export cannot
reproduce bootstrap draws or verify raw cluster files omitted from the export.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, median


HERE = Path(__file__).resolve().parent
TASKS = ("Acoustic", "RB", "CFD", "Maze")
FOLDS = TASKS[:3]
LAYOUTS = ("H9", "Farthest", "Random", "PODQR", "Variance", "Target")
METRICS = ("change_center", "change", "field_center", "field")
TRACKED = ("full48", "full48Updated", "Trace", "Hold", "SpectralProbe", "FNO48", "ConvGRU48")
CPU = ("Mean", "HistoryMean", "Harmonic", "Ridge", "KRR", "AKR", "GP", "DMD",
       "SpectralProbe", "SpectralPrior", "SpectralFlat", "Cone", "ConeLocal",
       "ConeGlobal", "Trace", "Hold")
MATCHED = ("FNO48", "ConvGRU48")
ABLATIONS = ("static48", "single48", "blind48", "direct48")
PRIMARY = ("full", "FNO", "ConvGRU")
LEGACY = ("Flow", "RefFNO", "RefConvGRU")
TABLES = ("errors", "coverage", "trajectories", "diagnostics", "contrasts", "macro")
GROUPS = (("slots_0_3", range(4)), ("slots_4_7", range(4, 8)), ("all", range(8)))
COUNTS = dict(errors=696, coverage=144, trajectories=10752, diagnostics=192,
              contrasts=612, macro=216)
MAIN = ("Target", "full48", "strong", "change_center")


def require(ok, issue):
    if not ok:
        raise ValueError(str(issue))


def digest(content):
    return hashlib.sha256(content).hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def equal(actual, expected, issue):
    if not math.isclose(float(actual), float(expected), rel_tol=5e-9, abs_tol=5e-10):
        raise ValueError(f"{issue}, got {actual}, expected {expected}")


def number(row, field):
    value = float(row[field])
    require(math.isfinite(value), ("non-finite", field))
    return value


def read_json(path):
    def distinct(pairs):
        data = dict(pairs)
        require(len(pairs) == len(data), ("duplicate JSON key", path))
        return data
    return json.loads(path.read_bytes(), object_pairs_hook=distinct)


def index(rows, keys):
    result = {}
    for row in rows:
        key = tuple(str(row[k]) for k in keys.split())
        require(key not in result, ("duplicate row", key))
        result[key] = row
    return result


def sealed_names():
    names = {"selection.json", "source/manifest.json", "queries/manifest.json", "compute.csv"}
    names.update("layouts/" + t + ".json" for t in FOLDS)
    for task in TASKS:
        for loc in LAYOUTS:
            stem = f"{task}.{loc}"
            names.update(("analytic/" + stem + ".npz", "analytic/" + stem + ".json",
                          "trace/" + stem + ".npz"))
            for i in range(8):
                key = f"{stem}.{i}"
                names.update(("pred/" + key + ".npz", "pred/" + key + ".json",
                              "risk/" + key + ".npz"))
    return names


def read_export(root, pin=None):
    audit = read_json(root / "audit.json")
    if (root / "seal.pin").exists():
        supplied = (root / "seal.pin").read_text(encoding="utf-8-sig").strip()
        require(pin is None or supplied == pin, "supplied pin differs from seal.pin")
        pin = supplied
    require(valid_digest(pin) and audit["pin"] == pin, "missing or wrong independent seal pin")
    require(audit["rows"] == COUNTS, "wrong audit counts")
    files = audit["files"]
    expected = {t + ".csv" for t in TABLES + ("compute",)} | {"seal.json"}
    require(set(files) == expected, "wrong exported file inventory")
    for name in expected:
        require(digest((root / name).read_bytes()) == files[name], ("digest mismatch", name))
    require(files["seal.json"] == pin, "sealed file digest differs from pin")
    for field, filename in (("scoring", "score.py"), ("statistics", "stats.py")):
        raw = (HERE / filename).read_bytes()
        require(audit[field] in {digest(raw), digest(raw.replace(b"\r\n", b"\n"))},
                ("scoring code differs from checkout", filename))
    entries = read_json(root / "seal.json")
    require(set(entries) == sealed_names() and all(map(valid_digest, entries.values())),
            "incorrect 655-entry inventory")
    require(entries["compute.csv"] == files["compute.csv"], "unsealed compute table")
    reference = read_json(HERE / "ranges.json")
    manifests = reference["manifests"]
    for stage in ("source", "queries"):
        require(entries[stage + "/manifest.json"] == manifests[stage], ("manifest", stage))
    require(audit["labels"] == manifests["labels"], "label manifest hash")
    selection = reference["selection"]
    canonical = (json.dumps(selection, sort_keys=True, indent=2) + "\n").encode()
    require(entries["selection.json"] == digest(canonical), "trajectory selection hash")
    rows = {}
    for k in TABLES + ("compute",):
        with (root / (k + ".csv")).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows[k] = list(reader)
            require(len(reader.fieldnames) == len(set(reader.fieldnames)), ("duplicate columns", k))
        require(len(rows[k]) == COUNTS.get(k, 1200) and all(
            None not in row and None not in row.values() for row in rows[k]), ("row count or shape", k))
    return rows, selection, pin


def fits(where):
    if where == "Legacy":
        return [(a, cap, 9216) for cap in (12, 48, 192) for a in LEGACY]
    cases = [(a, 48, 384) for a in PRIMARY]
    if where in ("Target", "H9"):
        cases.extend((a, cap, 384) for cap in (12, 192) for a in PRIMARY)
        cases.extend((a[:-2], 48, 384) for a in ABLATIONS)
    if where == "Target":
        cases.extend((a, 48, 192) for a in PRIMARY)
    return cases


def predictions(where):
    labels = {a + str(cap) + ("Half" if n == 192 else "") for a, cap, n in fits(where)}
    if where == "H9":
        labels.update("H9" + a + str(cap) for a, cap, n in fits("Legacy"))
        labels.update(["Mixer", "DelayRoute"])
    updated = {k + "Updated" for k in labels if k.startswith(("full", "H9"))}
    return labels | updated | set(CPU) | {"Reversed"}


def check_compute(rows):
    data = index(rows, "fold layout name cap training_rows seed")
    groups = []
    for fold in FOLDS:
        for where in LAYOUTS + ("Legacy",):
            for arm, cap, size in fits(where):
                key = fold, where, arm, str(cap), str(size)
                cohort = [data[key + (str(s),)] for s in range(8)]
                for row in cohort:
                    steps, chosen, best = (int(row[k]) for k in ("steps", "selected_step", "best_step"))
                    sec, wall, attempted = (number(row, k) for k in ("seconds", "wall", "attempted"))
                    require(0 < sec <= cap and attempted >= sec and wall > 0 and
                            0 < best <= steps and chosen in (0, best) and
                            best % 16 == steps % 16 == 0 and int(row["params"]) > 0 and
                            valid_digest(row["sha256"]), ("invalid fit", key))
                    v0, v1 = number(row, "prior"), number(row, "best")
                    require(v0 >= 0 and v1 >= 0, "negative validation loss")
                    # Legacy preselection is evaluated again in a separate pass.
                    if where != "Legacy":
                        require(bool(chosen) == (v1 < v0), ("selection mismatch", key))
                for label, slots in GROUPS:
                    part = [cohort[i] for i in slots]
                    rates = [int(a["steps"]) / float(a["seconds"]) for a in part]
                    groups.append(dict(fold=fold, layout=where, name=arm, cap=cap,
                                       training_rows=size, slots=label, fits=len(part),
                                       updated=sum(int(a["selected_step"]) > 0 for a in part),
                                       median_steps=median(int(a["steps"]) for a in part),
                                       median_steps_per_s=median(rates), mean_steps_per_s=fmean(rates),
                                       sum_update_s=math.fsum(float(a["seconds"]) for a in part),
                                       sum_wall_s=math.fsum(float(a["wall"]) for a in part)))
    require(len(data) == 1200, "fit count")
    return data, groups


def speed_differences(groups):
    """Compare matched training recipes before pooling any throughput ratios."""
    by_key = index(groups, "fold layout name cap training_rows slots")
    pairs = []
    for key, a in by_key.items():
        if key[-1] != GROUPS[0][0]:
            continue
        b = by_key[key[:-1] + (GROUPS[1][0],)]
        left = number(a, "median_steps_per_s")
        right = number(b, "median_steps_per_s")
        pairs.append(dict(fold=a["fold"], layout=a["layout"], name=a["name"], cap=a["cap"],
                          training_rows=a["training_rows"], slots_0_3_median_steps_per_s=left,
                          slots_4_7_median_steps_per_s=right,
                          slots_4_7_vs_0_3_speed_pct=100*(right/left-1),
                          slots_0_3_updated=a["updated"], slots_4_7_updated=b["updated"]))
    require(len(pairs) == 150, "expected 150 matched recipes")
    return pairs


def check_errors(rows, individual, selection):
    errors = index(rows, "task layout name")
    ids = index(individual, "task layout name idx")
    for task in TASKS:
        group = selection[task]["group"]
        require(len(group) == len(set(group)) == 64, ("trajectory groups", task))
        for loc in LAYOUTS:
            for arm in predictions(loc):
                key = task, loc, arm
                r = errors[key]
                for metric in METRICS:
                    require(number(r, metric) >= 0, ("negative error", key, metric))
                a, c = number(r, "rms_ratio"), number(r, "cosine")
                require(a >= 0 and abs(c) <= 1.0000001, ("invalid motion", key))
                equal(number(r, "skill_pct"), 100*(2*a*c - a*a), ("motion identity", key))
            for arm in TRACKED:
                key = task, loc, arm
                tracks = [ids[key + (str(i),)] for i in range(64)]
                require([r["group"] for r in tracks] == group, ("trajectory order", key))
                for metric in METRICS:
                    values = [number(r, metric) for r in tracks]
                    require(min(values) >= 0, ("negative trajectory RMSE", key))
                    equal(fmean(values), errors[key][metric], ("trajectory mean", key, metric))
    return errors


def validate_coverage(rows, errors):
    table = index(rows, "task layout scale scope")
    for t in TASKS:
        for w in LAYOUTS:
            for scale in ("modal", "constant", "trace"):
                for scope in ("field", "center"):
                    key = t, w, scale, scope
                    r = table[key]
                    a, b = number(r, "joint_pct"), number(r, "marginal_pct")
                    require(0 <= a <= b <= 100 and
                            0 <= number(r, "mean_width") <= number(r, "interval_score") + 1.e-9,
                            ("coverage bounds", key))
                    for count in (16, 32, 48):
                        require(number(r, "rmse_keep" + str(count)) >= 0, ("coverage risk", key))
                    arm = "Trace" if scale == "trace" else "full48"
                    metric = "change_center" if scope == "center" else "change"
                    # Same residual computed with a different subtraction order.
                    equal(number(r, "rmse"), errors[t, w, arm][metric], ("coverage RMSE", key))


def check_diagnostics(rows, errors, compute):
    diag = index(rows, "task layout seed")
    out = []
    for task in TASKS:
        fold = "Acoustic" if task == "Maze" else task
        for layout in LAYOUTS:
            series = [diag[task, layout, str(i)] for i in range(8)]
            for i, row in enumerate(series):
                fit = compute[fold, layout, "full", "48", "384", str(i)]
                require(int(row["selected"]) == int(int(fit["selected_step"]) > 0),
                        ("decision differs from compute", task, layout, i))
                align, cost = number(row, "alignment"), number(row, "cost")
                require(cost >= 0, "negative correction cost")
                equal(number(row, "net"), align-cost, "correction energy identity")
                for k in ("motion_unresolved", "noise_gain", "spread", "gate", "mismatch"):
                    require(number(row, "trained_" + k) >= 0, ("invalid diagnostic", k))
            for label, slots in GROUPS:
                part = [series[i] for i in slots]
                updated = 100*fmean(float(r["net"]) for r in part)
                deployed = 100*fmean(float(r["net"])*int(r["selected"]) for r in part)
                out.append(dict(task=task, layout=layout, slots=label,
                                selected=sum(int(r["selected"]) for r in part), seeds=len(part),
                                updated_alignment_pp=100*fmean(float(r["alignment"]) for r in part),
                                updated_cost_pp=100*fmean(float(r["cost"]) for r in part),
                                updated_skill_gain_pp=updated, deployed_skill_gain_pp=deployed))
                # The deployed fallback is rounded through the packed FP32 prior.
                # The independent SpectralProbe table uses the FP64 prediction.
                out[-1]["fallback_rounding_pp"] = ""
                if label == "all":
                    base = number(errors[task, layout, "SpectralProbe"], "skill_pct")
                    exact = number(errors[task, layout, "full48Updated"], "skill_pct") - base
                    actual = number(errors[task, layout, "full48"], "skill_pct") - base
                    equal(exact, updated, ("pooled skill increment", task, layout))
                    if out[-1]["selected"] == 8:
                        equal(actual, deployed, ("all updates accepted", task, layout))
                    out[-1]["fallback_rounding_pp"] = actual - deployed
    return out


def comparisons():
    """Independent reconstruction of the prespecified set of keys."""
    main, extras = set(), set()
    for metric in METRICS:
        for loc in ("Target", "H9"):
            for kind in ("strong", "matched", "ablation", "Trace", "Hold",
                         "SpectralProbe", "Reversed", "full_pool"):
                main.add((loc, "full48", kind, metric))
        for arm in ("full48", "FNO48", "ConvGRU48", "Trace", "SpectralProbe"):
            for kind in ("layouts", "H9layout"):
                main.add(("Target", arm, kind, metric))
        main.add(("H9", "full48", "historical", metric))
    for loc in ("Target", "H9"):
        for kind in ABLATIONS:
            extras.add((loc, "full48", kind, METRICS[0]))
        for arm in PRIMARY + (tuple("H9"+k for k in LEGACY) if loc == "H9" else ()):
            if loc == "Target":
                extras.add((loc, arm+"48", arm+"48Half", METRICS[0]))
            for suffix in (("", "Updated") if arm == "full" or arm.startswith("H9") else ("",)):
                for cap in ("48", "192"):
                    extras.add((loc, arm+cap+suffix, arm+"12"+suffix, METRICS[0]))
        for cap in ("12", "48", "192"):
            extras.add((loc, "full"+cap+"Updated", "SpectralProbe", METRICS[0]))
    return main, extras


def controls(errors, task, loc, arm, comparison, metric):
    if comparison in ("layouts", "H9layout"):
        layouts = ["H9"] if comparison == "H9layout" else [w for w in LAYOUTS if w != loc]
        return {w: number(errors[task, w, arm], metric) for w in layouts}
    if comparison == "strong":
        names = CPU + MATCHED
    elif comparison == "historical":
        names = CPU + MATCHED + ("Mixer", "DelayRoute", "H9Flow48", "H9RefFNO48", "H9RefConvGRU48")
    elif comparison == "matched":
        names = MATCHED
    elif comparison == "ablation":
        names = ABLATIONS
    elif comparison == "full_pool":
        names = [a for a in predictions(loc) if a != arm and a != "Reversed" and "Updated" not in a]
    else:
        names = (comparison,)
    return {a: number(errors[task, loc, a], metric) for a in names}


def validate_bounds(r):
    prefixes = ("", "block_", "crossed_", "crossed_track_")
    require(int(r["draws"]) == 10000, "unexpected bootstrap count")
    for prefix in prefixes:
        lo, one, hi = (number(r, prefix + k) for k in ("lo95", "lower_one_sided95", "hi95"))
        require(lo <= one <= hi <= 100., ("interval order", prefix))
    for output, key in (("adjusted_lower", "lo95"), ("one_sided_lower", "lower_one_sided95")):
        equal(r[output], min(number(r, p+key) for p in prefixes[:3]), output)


def check_contrasts(rows, averaged, errors, selection):
    comparisons_by_id = index(rows, "task layout arm comparison metric")
    macros = index(averaged, "weights layout arm comparison metric")
    repeated, extra = comparisons()
    gains, primary = {}, []
    for key in sorted(repeated | extra):
        location, arm, kind, metric = key
        for task in TASKS:
            k = (task,) + key
            row = comparisons_by_id[k]
            validate_bounds(row)
            require(int(row["n"]) == 64 and int(row["blocks"]) == len(set(selection[task]["block"])),
                    ("panel counts", k))
            err = number(errors[task, location, arm], metric)
            vals = controls(errors, task, *key)
            low = min(vals.values())
            require(low > 0, ("zero comparator error", k))
            # Means over 512 rows may differ by roundoff when reduced seed-first.
            equal(vals[row["control"]], low, ("winner outside minimum", k))
            gain = 100 * (1 - err / low)
            for col, value in (("error", err), ("control_error", low), ("gain_pct", gain)):
                equal(row[col], value, ("contrast", k, col))
            wins = int(row["seed_wins"])
            require(0 <= wins <= 8, ("seed wins", k))
            stable = wins == 8 and gain > .0001 and number(row, "adjusted_lower") > 0
            require(str(row["stable"]) == str(stable), ("stability rule", k))
            gains[k] = gain
            if key == MAIN:
                primary.append(dict(task=task, designated=int(task in ("Acoustic", "RB")),
                    control=row["control"], error=err, control_error=low, gain_pct=gain,
                    seed_wins=wins, adjusted_lower=float(row["adjusted_lower"]), stable=stable,
                    pooled_skill_pct=number(errors[task, location, arm], "skill_pct")))
        if key not in repeated:
            continue
        for weighting in ("family", "panel"):
            row = macros[(weighting,) + key]
            validate_bounds(row)
            require((int(row["n"]), int(row["families"]), int(row["panels"])) == (256, 3, 4),
                    ("macro counts", key))
            weights = [1/6, 1/3, 1/3, 1/6] if weighting == "family" else [.25]*4
            mean = math.fsum(w*gains[(t,)+key] for w, t in zip(weights, TASKS))
            equal(row["gain_pct"], mean, ("macro average", weighting, key))
    return primary


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(root, output, pin=None):
    root, output = Path(root), Path(output)
    require(not output.exists(), "use a new directory for independent results")
    rows, selection, seal = read_export(root, pin)
    compute, speed = check_compute(rows["compute"])
    matched_speed = speed_differences(speed)
    errors = check_errors(rows["errors"], rows["trajectories"], selection)
    validate_coverage(rows["coverage"], errors)
    diagnostics = check_diagnostics(rows["diagnostics"], errors, compute)
    primary = check_contrasts(rows["contrasts"], rows["macro"], errors, selection)
    output.mkdir(exist_ok=False, parents=True)
    for name, records in (("primary", primary), ("speed_by_slot_group", speed),
                          ("speed_differences", matched_speed),
                          ("skill_by_slot_group", diagnostics)):
        table(output / (name + ".csv"), records)
    difference = max(abs(r["fallback_rounding_pp"]) for r in diagnostics if r["slots"] == "all")
    rate = median(r["slots_4_7_vs_0_3_speed_pct"] for r in matched_speed)
    primary_wins = sum(r["stable"] and r["designated"] for r in primary)
    summary = dict(seal=seal, rows=COUNTS, fit_count=len(compute), sealed_paths=655,
                   primary_stable=primary_wins, primary_count=2,
                   median_paired_speed_pct=rate,
                   max_abs_fallback_difference_pp=difference,
                   accepted_gpu_hours=math.fsum(number(r, "seconds") for r in rows["compute"]) / 3600,
                   primary=primary)
    (output/"summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
                                       + "\n", encoding="utf-8")
    text = [
        "# H10 compact export check", "",
        f"Stable against the strongest prespecified control on {primary_wins}/2 primary panels.",
        "The two other panels are secondary. Positive gain means lower mean center change RMSE.",
        "", "| Panel | Control | Gain | Lowest 95% bound | Seed wins |",
        "|---|---|---:|---:|---:|",
    ]
    for row in primary:
        text.append(f"| {row['task']} | {row['control']} | {row['gain_pct']:+.4f}% | "
                    f"{row['adjusted_lower']:+.4f}% | {row['seed_wins']}/8 |")
    text.extend([
        "", "The signed changes use 64 trajectories per panel. Maze shares the acoustic fits.",
        "The compact export contains seven predictor trajectories averaged across the eight seeds.",
        "All four endpoints for these seven predictors were reconciled with their aggregate means.",
        "All panel and macro point gains, selected controls and interval decision rules were checked.",
        "The archive omits the seed-by-trajectory table, so seed wins and bootstrap quantiles",
        "are inputs to the rule check. The recorded pin binds the 655-entry manifest. Files outside",
        "this export require verification on the scoring host.", "",
        "Slot groups 0–3 and 4–7 represent planned host assignments. The tables include no GPU",
        "serial numbers or observed host IDs. Step rates can depend on time, occupancy and model.",
        f"The median speed difference of slots 4–7 versus 0–3 is {rate:+.3f}% across 150 matched recipes.",
        "The skill table measures increments over SpectralProbe in percentage points of pooled MSE",
        "skill. Updated includes rejected fits. Deployed sets rejected corrections to zero.",
        f"The largest gap to the actual deployed skill difference is {difference:.6g} percentage points.",
        "A fallback passes the prior through FP32 packing while the independent control remains FP64.",
        "A large gap requires checking individual predictions.", "",
        f"Accepted update time across 1,200 fits totals {summary['accepted_gpu_hours']:.3f} GPU hours.",
        "This excludes setup, validation, inference and discarded updates.", "",
    ])
    (output/"SUMMARY.md").write_text("\n".join(text), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pin")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.output, args.pin), indent=2))
