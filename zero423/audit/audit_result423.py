"""Offline receipt audit for the production export423.py ZIP. Requires NumPy.

python -B -X utf8 zero423/audit/audit_result423.py outputs/results423.zip --sha256 <cluster_digest>

Read-only. No checkpoint deserialization or archive extraction. A matching outer
digest should come from the cluster separately from the downloaded archive.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import zipfile
import zlib

import numpy as np


PINS = {
    "runs": "40a9334d5cd46e522a48a28be093f06258c81ee77a4c8c0ea0d5a5ea825009a5",
    "config": "111e060e536c3709cff21a5557c925b329728dcb3d755af3c71d07e2b233b87a",
    "code": "a55e9d58e15bb919b872f7ff6154c72be4ba9e7acc6c1eb06a94c043c2608f12",
}
PILOT = "ad8d09a0fc1eb2d9da7db63bc7828bd6414b38601d8835eb139321aac269909a"
INPUTS = "AA AF AG AR AR0 CH HX HXN LC LDC LDN LK LR OD ON OP RD RN RP RW".split()
SEEDS = ("13", "29", "47")
STRICT = ("LDC", "HX", "AR", "CH", "AA", "AG", "LK")
PRIMARY = tuple(t + "/test" for t in STRICT[:3])
# Counts from the deployed split manifests, CH production configuration and
# AirfRANS split definitions. XC evaluates the held-out RD test set.
CASES = dict(LDC=988, LR=988, LC=988, LDN=988, HX=310, HXN=310,
             RP=256, RW=256, RN=128, XC=128, LK=748, CH=128,
             AR=496, AR0=496, AA=196, AG=511, AF=200, OP=1800, OD=1800, ON=1800)
CHANNELS = dict(LDC=3, LR=3, LC=3, LDN=3, ON=3, HX=4, HXN=4, AR=4, AR0=4, AA=4, AG=4, AF=4)
FILES = ("rolling manifest freeze pilot score_receipts summary audit").split()
HEADER = ("task method seed view validation primary_nrmse all_nrmse groups fit_wall_s peak_bytes "
          "primary_physical_rmse all_mean_relative_l2").split()
SCOPE = ("Conditional paired group bootstrap, fixed fits, exploratory per-task intervals "
         "without multiplicity adjustment.")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pretty(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def is_pin(v):
    return isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def nonneg(x):
    return number(x) and x >= 0


def near(x, y):
    return number(x) and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def archive(path, expected):
    check(0 < path.stat().st_size <= 96 << 20, "unexpected ZIP size")
    blob = path.read_bytes()
    digest = sha(blob)
    if expected:
        check(digest == expected.lower(), "outer SHA-256 mismatch")
    keys = {k + ".json" for k in FILES} | {"metrics.csv", "pilot.csv"}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        check(sorted(z.namelist()) == sorted(keys | {"SHA256SUMS"}), "missing, duplicate or extra ZIP entry")
        check(sum(i.file_size for i in z.infolist()) <= 128 << 20, "expanded size exceeds limit")
        data = {name: z.read(name) for name in keys}
        sums = "".join(f"{sha(data[k])}  {k}\n" for k in sorted(keys)).encode()
        check(z.read("SHA256SUMS") == sums, "internal SHA-256 mismatch")
    docs = {}
    for k in FILES:
        b = data[k + ".json"]
        docs[k] = json.loads(b)
        encode = canonical if k in {"score_receipts", "audit"} else pretty
        check(b == encode(docs[k]), f"noncanonical, duplicate-key or nonfinite JSON in {k}")
    return digest, docs, data


def views(t):
    if t == "XC":
        return ["0", "1", "4", "16"]
    if t in ("OP", "OD", "ON"):
        alt = ["view_" + s for s in ("C256", "G256", "L256", "U1024")]
        return ["test", *alt, "confirm", *["confirm_" + k for k in alt]]
    if t == "CH":
        return ["test", "test_2x", "test_4x", "test_pre"]
    if t in ("AA", "AG", "AR"):
        return ["test", "view_NoTaps"]
    return ["test"]


def protocol(d, data):
    st, m, f, p = (d[k] for k in ("rolling", "manifest", "freeze", "pilot"))
    check(st["state"] == "complete" and st["fits"] == st["total"] == 423 and st["verified"] == INPUTS
          and number(st["updated"]) and st["updated"] > 0, "not complete")
    check(set(m) == set(PINS) | {"data", "smoke"} and m["smoke"] is False
          and sorted(m["data"]) == INPUTS and all(map(is_pin, m["data"].values())), "input receipts")
    for key, pin in PINS.items():
        allowed = {pin}
        if key == "code":
            allowed.add("8b7212239b57acf71d5434bc85785fdd4e0d6705ea9b6b23cb59bbc12cdca4f8")  # LF checkout of 93497db
        check(sha(canonical(m[key])) in allowed, "wrong production " + key)
    ids = m["runs"]
    check(len(set(ids)) == len(ids) == 423 and set(ids) == set(f["models"]) == set(d["score_receipts"])
          and f["manifest_sha256"] == sha(data["manifest.json"]), "global freeze and receipt identities")
    check(sha(canonical(list(p))) == PILOT, "pilot IDs")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["task", "method", "minutes"])
    for run, seconds in p.items():
        check(seconds == f["models"][run]["seconds"], "pilot timing for " + run)
        writer.writerow([*run.split("-")[:2], seconds / 60])
    check(data["pilot.csv"] == buf.getvalue().encode(), "pilot CSV")
    check([d["audit"][k] for k in ("fits", "scores", "metric_rows", "contrasts")]
          == [423, 423, 1059, 56], "export counts")
    return ids


def validation(name, f, r):
    t, model, seed = name.split("-")
    check(f["run"] == name and f["seed"] == int(seed) and number(f["seconds"]) and f["seconds"] > 0
          and is_pin(f["sha256"]) and f["sha256"] == r["checkpoint_sha256"]
          and sha(pretty(f)) == r["fit_sha256"] and is_pin(r["score_sha256"])
          and set(r["views"]) == set(views(t)), "fit, checkpoint or score binding for " + name)
    h = f["history"]
    if model == "XGB":
        check(f["checkpoint"] == "best.ubj" and f["parameters"] is f["peak_bytes"] is None
              and len(h) == 1 and h[0]["step"] == 350 and nonneg(h[0]["validation"]["error"]),
              "tree receipt for " + name)
        return h[0]["validation"]["error"]
    check(f["checkpoint"] == "best.pt" and f["parameters"] > 0 and f["peak_bytes"] > 0
          and [v["step"] for v in h] == list(range(500, 5001, 500)), "training schedule for " + name)
    for step in h:
        errors = [v["error"] for v in step["validation"]]
        check(len(errors) == (3 if t == "XC" else 1) and all(map(nonneg, errors))
              and number(step["train_loss"]) and nonneg(step["score"])
              and near(step["score"], math.fsum(errors) / len(errors)), "validation for " + name)
    return min(step["score"] for step in h)


def collect(d, data, ids):
    # report.py draws when it reaches the first P row for a task/view. Some
    # baseline rows precede P, so first appearance of a task is insufficient.
    rows = csv.reader(io.StringIO(data["metrics.csv"].decode(), newline=""), strict=True)
    check(next(rows, None) == HEADER, "metrics header")
    pool, order = {}, {}
    for run in ids:
        t, m, seed = run.split("-")
        f, r = d["freeze"]["models"][run], d["score_receipts"][run]
        val = validation(run, f, r)
        for view in views(t):
            row = next(rows, [])
            label = t + "/" + view
            if m == "P":
                order.setdefault(label, None)
            where = run + "/" + view
            check(len(row) == len(HEADER) and row[:4] == [t, m, seed, view]
                  and row[4] == str(val) and row[8] == str(f["seconds"])
                  and row[9] == ("" if m == "XGB" else str(f["peak_bytes"])), "CSV identity for " + where)
            primary, overall = map(float, row[5:7])
            phys, rel = map(json.loads, row[10:12])
            v = r["views"][view]
            g = v["group_mse"]
            check(isinstance(g, list) and 0 < len(g) == int(row[7]) <= v["cases"]
                  and all(map(nonneg, g)) and nonneg(primary) and nonneg(overall)
                  and near(primary, math.sqrt(math.fsum(g) / len(g))), "primary errors for " + where)
            check(isinstance(phys, list) and phys and all(map(nonneg, phys))
                  and ((rel is None and m == "XGB") or
                       (isinstance(rel, list) and len(rel) == len(phys) and all(map(nonneg, rel)))),
                  "channel metrics for " + where)
            cases = 600 if view.startswith("confirm") else CASES[t]
            groups = {"LK": 67, "CH": 64}.get(t, cases)
            check((len(g), v["cases"], len(phys)) == (groups, cases, CHANNELS.get(t, 1)),
                  "wrong production groups, cases or channels for " + where)
            if t not in ("AA", "AG", "AR", "AR0"):
                check(near(overall, primary), "unexpected core/all difference for " + where)
            scale = (phys[0] / primary) ** 2 if t == "XC" and primary else 1.
            check(near(v["physical_factor"], scale) and (t != "XC" or len(phys) == 1),
                  "physical scaling for " + where)
            method = pool.setdefault(label, {}).setdefault(m, {})
            check(seed not in method, "duplicate " + where)
            method[seed] = (val, np.asarray(g, dtype=float) * scale)
    check(next(rows, None) is None and len(pool) == 56 and order.keys() == pool.keys()
          and sum(len(methods) for methods in pool.values()) * 3 == 1059, "metrics count")
    return {k: pool[k] for k in order}


def check_stats(doc, ratio, sample, label, ref=None):
    keys = {"reduction_pct", "bootstrap95_pct"} | ({"reference"} if ref else set())
    lo, hi = np.quantile(100 * (1 - sample), [.025, .975])
    a, b = doc["bootstrap95_pct"]
    check(set(doc) == keys and doc.get("reference") == ref and near(doc["reduction_pct"], 100 * (1 - ratio))
          and near(a, lo) and near(b, hi) and a <= b, "reference, effect or bootstrap mismatch for " + label)
    return f"{100 * (1 - ratio):+.3f}% [{lo:+.3f}, {hi:+.3f}]"


def summarize(pool, summary, show_all):
    contrasts = summary["contrasts"]
    check(set(contrasts) == set(pool) and summary["scope"] == SCOPE, "contrast scope")
    rng = np.random.default_rng(20261213)
    primary, lines = {}, {}
    for label, methods in pool.items():
        scores, losses = {}, {}
        for m, seeds in methods.items():
            check(set(seeds) == set(SEEDS), "missing seed for " + label + "/" + m)
            scores[m] = np.mean([seeds[s][0] for s in SEEDS])
            losses[m] = np.stack([seeds[s][1] for s in SEEDS])
        ref = min((v, m) for m, v in scores.items() if m not in ("P", "S", "I"))[1]
        model, base = (losses[m].mean(0) for m in ("P", ref))
        ratio = np.sqrt(model.mean() / max(1e-20, base.mean()))
        draws = []
        for _ in range(100):
            ii = rng.integers(0, len(base), size=(100, len(base)))
            draws.append(np.sqrt(model[ii].mean(1) / np.maximum(1e-20, base[ii].mean(1))))
        sample = np.concatenate(draws)
        effect = check_stats(contrasts[label], ratio, sample, label, ref)
        if label in PRIMARY:
            primary[label] = (ratio, sample)
        # Context-capable alternatives in BASELINES.md. This subset contrast
        # is descriptive only and never replaces the protocol's reference.
        contextual = [(v, m) for m, v in scores.items() if m in ("DK", "NP", "B", "ICON")]
        extra = []
        if contextual and label != "XC/0":
            extra.append(("ctx", min(contextual)[1]))
        extra.extend(("abl", m) for m in ("S", "I") if m in losses)
        deltas = " ".join(f"{k}={m} {100*(1-np.sqrt(model.mean()/max(1e-20,losses[m].mean()))):+.3f}%"
                          for k, m in extra)
        per_seed = 100 * (1 - np.sqrt(losses["P"].mean(1) / np.maximum(1e-20, losses[ref].mean(1))))
        seeds = "/".join(f"{x:+.2f}" for x in per_seed)
        lines[label] = (f"{label:<24} groups={len(base):4} vs {ref:<5} {effect}  "
                        f"seeds={seeds}  {deltas}").rstrip()
    ratio = np.prod([primary[k][0] for k in PRIMARY]) ** (1 / 3)
    sample = np.prod([primary[k][1] for k in PRIMARY], axis=0) ** (1 / 3)
    value = check_stats(summary["three_task_primary"], ratio, sample, "three_task_primary")
    print("Verified 423 fits (420 neural, 3 XGB), 423 score receipts, 1,059 rows and 56 contrasts.")
    print("20 tasks, 141 task-method pairs, seeds 13/29/47. Views reuse models.")
    print("LDC/HX/AR geometric mean error ratio expressed as reduction:", value)
    print("P vs lowest mean validation error among tested external baselines. Positive favors P.")
    print("Paired group bootstrap 95% intervals, 10,000 draws conditional on fixed fits and selection.")
    print("Exploratory, no multiplicity adjustment. Seed-specific reductions (%) are descriptive.")
    print("ctx uses the validation winner among B/DK/ICON/NP with source context. abl compares S or I.")
    print("These supplementary point estimates do not change the reference. All models are local adaptations.")
    main = [t + "/test" for t in STRICT]
    print("Strict zero-interior test views:")
    for label in main:
        print(lines[label])
    if show_all:
        print("Other views, including different observation budgets:")
        for label in sorted(set(lines) - set(main)):
            print(lines[label])
    print("Only exported receipts were audited. Raw scores, group IDs, data and checkpoint files are absent.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_file", type=Path)
    parser.add_argument("--sha256", help="SHA-256 printed independently by the cluster exporter")
    parser.add_argument("--all", action="store_true", help="display all 56 verified task views")
    a = parser.parse_args()
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            digest, docs, data = archive(a.zip_file, a.sha256)
            ids = protocol(docs, data)
            pool = collect(docs, data, ids)
            summarize(pool, docs["summary"], a.all)
            print("ZIP SHA-256", digest, "(matched)" if a.sha256 else "(no independent digest supplied)")
    except (ArithmeticError, OSError, RuntimeError, ValueError, LookupError, TypeError, AttributeError,
            EOFError, zipfile.BadZipFile, zlib.error, csv.Error) as exc:
        print("AUDIT FAILED:", type(exc).__name__, str(exc)[:250], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
