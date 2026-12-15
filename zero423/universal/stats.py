"""Audit a universal operator against the original sparse 423 campaign.

Run with OLD.zip NEW.zip --out FOLDER --sha256 NEW_SHA256.
Use the archived validation choice for the historical benchmark comparison.
The test-best external comparison and all subgroup analyses are descriptive.
All draws condition on fitted models. Seeds and grid refinements are paired,
not counted as extra sample groups. No raw group names are exported.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ORIGINAL = "d13c71aa9d3aa4984c966b7f7a4c4a667bdb84d41874cc727c272dddb3aa780f"
SEEDS = ("13", "29", "47")
TASKS = ("LDC", "HX", "AR", "AA", "AG", "CH", "LK")
SCALES = ("test", "test_2x", "test_4x", "test_pre")


def check(valid, detail):
    if not valid:
        raise ValueError(detail)


def digest(raw):
    return sha256(raw).hexdigest()


def decode(raw):
    def unique(pairs):
        d = dict(pairs)
        check(len(d) == len(pairs), "duplicate JSON key")
        return d
    return json.loads(raw, object_pairs_hook=unique)


def member(z, name):
    check(z.namelist().count(name) == 1, "missing or duplicate file " + name)
    return z.read(name)


def history(z, task, view, receipts, metrics, contrasts):
    """Group losses in export423's sorted ID order. The compact ZIP omits IDs."""
    names = sorted({m for t, v, m, s in metrics if t == task and v == view})
    errors, validation = {}, {}
    for m in names:
        folds, losses = [], []
        for seed in SEEDS:
            row = metrics[task, view, m, seed]
            old = receipts[f"{task}-{m}-{seed}"]["views"][view]
            a = np.array(old["group_mse"], dtype=float)
            check(old["physical_factor"] == 1 and a.shape == (int(row["groups"]),)
                  and np.isfinite(a).all() and (a >= 0).all()
                  and np.isclose(np.sqrt(a.mean()), float(row["primary_nrmse"]), rtol=1e-9),
                  "historical group loss mismatch")
            folds.append(a)
            losses.append(float(row["validation"]))
        errors[m] = np.stack(folds)
        validation[m] = np.mean(losses)
    external = sorted(set(names) - {"P", "S", "I"})
    best = min(external, key=lambda m: errors[m].mean())
    chosen = min(external, key=lambda m: validation[m])
    check(chosen == contrasts[f"{task}/{view}"]["reference"], "historical comparator mismatch")

    # Old P checkpoint scores provide the exact sorted group identifiers.
    # The compact export verified the ordering across every method and seed.
    run = f"{task}-P-13"
    anchor = "runs/" + run + "/scores.json"
    keys, units = None, None
    if anchor in z.namelist():
        raw = member(z, anchor)
        check(digest(raw) == receipts[run]["score_sha256"], "original score hash mismatch")
        item = decode(raw)
        check(item["run"] == run and item["checkpoint_sha256"] == receipts[run]["checkpoint_sha256"],
              "checkpoint mismatch")
        entry = item["views"][view]
        score = entry.get("core", entry)
        keys = sorted(score["mse_by_group"])
        arr = read_score(score, keys, None)
        check(np.allclose(arr.mean(1), errors["P"][0], rtol=1e-10, atol=1e-14),
              "original sorted group mismatch")
        units = np.divide(score["physical_rmse"], np.sqrt(arr.mean(0)),
                          out=np.zeros(arr.shape[1]), where=arr.mean(0) > 0)
        check((units > 0).all(), "unidentified physical units")
    return errors, chosen, best, keys, units


def read_score(score, keys, units):
    by = score["mse_by_group"]
    check(sorted(by) == keys and len(keys) == score["groups"] >= 2, "unpaired group IDs")
    a = np.asarray([by[g] for g in keys], dtype=float)
    phys = np.asarray(score["physical_rmse"], dtype=float)
    check(a.ndim == 2 and a.shape[1] > 0 and phys.shape == (a.shape[1],)
          and np.isfinite(a).all() and (a >= 0).all() and np.isfinite(phys).all()
          and (phys >= 0).all() and np.isclose(np.sqrt(a.mean()), score["error"],
                                               rtol=3e-6, atol=1e-12),
          "invalid pooled score or channel dimensions")
    if units is not None:
        check(phys.shape == units.shape and np.allclose(np.sqrt(a.mean(0))*units, phys,
                                                        rtol=2e-5, atol=1e-12),
              "physical unit or normalization mismatch")
    return a


def paired_draws(x, draws, seed):
    """Methods share the exact same resampled groups in each draw."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty((draws, x.shape[1]))
    for start in range(0, draws, 256):
        count = min(draws-start, 256)
        idx = rng.integers(n, size=(count, n)) + np.arange(count)[:, None]*n
        weights = np.bincount(idx.ravel(), minlength=count*n).reshape(count, n)
        out[start:start+count] = (weights/n) @ x
    return out


def pct(a, b):
    return 100*(1-a/b) if b > 0 else None


def contrast(a, b, boot_a, boot_b):
    """a and b hold seed by group MSE. Bootstrap vectors are on the MSE scale."""
    x, y = a.mean(0), b.mean(0)
    ca, cb = np.sqrt(x.mean()), np.sqrt(y.mean())
    ra, rb = np.sqrt(boot_a), np.sqrt(boot_b)
    dlo, dhi = np.percentile(ra-rb, [2.5, 97.5])
    lo, hi = np.percentile(100*(1-ra/rb), [2.5, 97.5]) if (rb > 0).all() else (None, None)
    keep = y > 0
    # A centered two-sided bootstrap test of the mean group MSE difference.
    # Ties (including identical models) have p=1.
    diff = (x-y).mean()
    centered = boot_a-boot_b-diff
    p = (1+np.sum(np.abs(centered) >= abs(diff))) / (len(centered)+1)
    # Sum excluded rows explicitly for high-dynamic-range cases.
    def without(v):
        return np.cumsum(np.r_[0., v[:-1]]) + np.cumsum(np.r_[0., v[:0:-1]])[::-1]
    leave = without(y)
    loo = 100*(1-np.sqrt(without(x)/leave)) if (leave > 0).all() else None
    out = dict(candidate_rmse=ca, reference_rmse=cb, delta_rmse=ca-cb, delta_lo=dlo, delta_hi=dhi,
               gain_pct=pct(ca, cb), gain_lo=lo, gain_hi=hi, group_wins=int((x < y).sum()),
               group_ties=int((x == y).sum()), groups=len(x), median_groups=int(keep.sum()),
               median_gain_pct=np.median(100*(1-np.sqrt(x[keep]/y[keep]))) if keep.any() else None,
               min_loo_gain_pct=loo.min() if loo is not None else None,
               max_loo_gain_pct=loo.max() if loo is not None else None,
               p_centered=p, p_holm=None)
    for s, i, j in zip(SEEDS, np.sqrt(a.mean(1)), np.sqrt(b.mean(1))):
        out["gain_"+s+"_pct"] = pct(i, j)
    return out


def holm(rows, family_size):
    """Missing tests count as p = 1, keeping the declared family fixed."""
    check(len(rows) <= family_size, "unexpected number of primary tests")
    bound = 0.
    for j, row in enumerate(sorted(rows, key=lambda r: r["p_centered"])):
        bound = max(bound, min(1., row["p_centered"] * (family_size-j)))
        row["p_holm"] = bound


def sensitivity(task, blocks, sub):
    """Optional secondary scores in original units or weather-balanced NRMSE.

    Reweighting the same lake profiles by weather cell tests sensitivity to
    spatial clustering. In CH, estimate errors in the *difference* between two
    commands applied to the same initial state. These scores are descriptive.
    """
    if task not in ("LK", "CH"):
        return None
    estimates = []
    for block in blocks:
        if task == "LK":
            x = block.get("weather_cell_balanced", {}).get("error")
        else:
            thermal = block.get("thermal", block.get("thermal_stats", {}))
            x = (thermal.get("paired_response_error_rms") if sub == "all"
                 else thermal.get(sub, {}).get("response_rmse"))
        if x is None:
            return None
        check(np.isfinite(x) and x >= 0, "invalid secondary metric")
        estimates.append(x)
    return float(np.sqrt(np.mean(np.square(estimates))))


def analyze(old, new, draws=10000, seed=20261215, allow_anonymous=False,
            original_sha256=ORIGINAL, new_sha256=None, candidate="Unified"):
    check(draws > 1 and seed >= 0, "invalid bootstrap parameters")
    check(digest(old) == original_sha256.lower(), "original ZIP hash mismatch")
    check(new_sha256 is None or digest(new) == new_sha256.lower(), "new ZIP hash mismatch")
    with ZipFile(io.BytesIO(old)) as z:
        manifest = digest(member(z, "manifest.json"))
        receipts = decode(member(z, "score_receipts.json"))
        contrasts = decode(member(z, "summary.json"))["contrasts"]
        metrics = {}
        for r in csv.DictReader(io.StringIO(member(z, "metrics.csv").decode("utf-8-sig"))):
            key = tuple(r[k] for k in ("task", "view", "method", "seed"))
            check(key not in metrics, "duplicate original metric")
            metrics[key] = r
    output, ranking, missing = [], [], []
    with ZipFile(io.BytesIO(new)) as z:
        scores = decode(member(z, "scores.json"))
        if "manifest.json" in z.namelist():
            check(digest(member(z, "manifest.json")) == manifest, "manifest hash mismatch")
        check(bool(scores), "empty score archive")
        for task in TASKS:
            expected = SCALES if task == "CH" else ("test",)
            for view in expected:
                methods = scores.get(task, {}).get(view, {})
                label = task+"/"+view
                if not methods:
                    missing.append(label)
                    continue
                errors, chosen, best, old_keys, units = history(z, task, view, receipts, metrics, contrasts)
                check(old_keys is not None or allow_anonymous, "missing group ID anchor "+label)
                keys = old_keys
                values = {}
                for method, blocks in sorted(methods.items()):
                    if set(blocks) != set(SEEDS):
                        missing.append(label+"/"+method+" expected seeds 13,29,47")
                        continue
                    rows = []
                    for s in SEEDS:
                        entry = blocks[s]
                        score = entry.get("core", entry)
                        if keys is None:
                            keys = sorted(score["mse_by_group"])
                        rows.append(read_score(score, keys, units))
                    x = np.stack(rows)
                    check(x.shape[:2] == errors["P"].shape, "different historical group count")
                    values[method] = x.mean(-1)
                    energies = x.mean((0, 1))
                    ranking.append(dict(task=task, view=view, method=method, groups=len(keys),
                                        pooled_rmse=np.sqrt(x.mean()),
                                        **{"rmse_"+s:np.sqrt(y.mean()) for s, y in zip(SEEDS, x)},
                                        channel_rmse=json.dumps(np.sqrt(energies).tolist()),
                                        channel_mse_share=json.dumps((energies/energies.sum()).tolist())
                                        if energies.sum() > 0 else None))
                if candidate not in values:
                    missing.append(label+"/"+candidate)
                    continue
                refs = [("validation", chosen, errors[chosen]), ("test_best", best, errors[best]),
                        ("original", "P", errors["P"]), ("original", "S", errors["S"])]
                refs.extend(("new", m, a) for m, a in values.items() if m != candidate)
                subsets = {"all":np.ones(len(keys), dtype=bool)}
                if task == "CH" and old_keys is not None:
                    for sub in ("id", "ood"):
                        mask = np.array([g.startswith("test-"+sub) for g in keys])
                        if mask.sum() >= 2:
                            subsets[sub] = mask
                for sub, mask in subsets.items():
                    a = values[candidate][:, mask]
                    extra = sensitivity(task, methods[candidate].values(), sub)
                    label = {"CH": "paired_response_rmse", "LK": "weather_cell_nrmse"}.get(task)
                    groups = np.stack([a.mean(0)] + [v[:, mask].mean(0) for _, _, v in refs], 1)
                    # Pair draws across CH views of the same families as well.
                    bs = paired_draws(groups, draws, [seed, TASKS.index(task), list(subsets).index(sub)])
                    for i, (kind, ref, b) in enumerate(refs, 1):
                        stats = contrast(a, b[:, mask], bs[:, 0], bs[:, i])
                        ref_blocks = (methods[ref].values() if kind == "new" else
                                      [receipts[f"{task}-{ref}-{s}"]["views"][view] for s in SEEDS])
                        extra_ref = sensitivity(task, ref_blocks, sub)
                        effect = (pct(extra, extra_ref) if extra is not None
                                  and extra_ref is not None else None)
                        output.append(dict(task=task, view=view, subset=sub, candidate=candidate,
                                           role=kind, reference=ref, group_ids_verified=old_keys is not None,
                                           secondary=label, candidate_secondary=extra,
                                           ref_secondary=extra_ref, secondary_gain_pct=effect,
                                           **stats))
    primary = [r for r in output if r["view"] == "test" and r["subset"] == "all"
               and r["role"] == "validation" and r["group_ids_verified"]]
    holm(primary, len(TASKS))
    meta = dict(original_sha256=digest(old), new_sha256=digest(new), draws=draws, bootstrap_seed=seed,
                missing=missing, primary_tests=len(primary), expected_primary_tests=len(TASKS),
                interval="Paired group percentile 95%, conditional on all fitted seeds and selections.",
                tests="Centered two-sided MSE bootstrap. Holm family is the seven original validation "
                      "comparators on test. Test-best and subgroup results are exploratory.",
                scope="Retrospective. Shared data across splits. Grid and pre-intervention views reuse cases.")
    return output, ranking, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sha256")
    p.add_argument("--candidate", default="Unified")
    p.add_argument("--allow-anonymous", action="store_true",
                   help="Use sorted IDs and check counts only if historical group IDs unavailable.")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    rows, ranking, meta = analyze(args.original.read_bytes(), args.new.read_bytes(),
                                  args.draws, args.seed, args.allow_anonymous,
                                  new_sha256=args.sha256, candidate=args.candidate)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, values in (("comparisons.csv", rows), ("ranking.csv", ranking)):
        with (args.out/name).open("w", encoding="utf8", newline="") as f:
            if values:
                w = csv.DictWriter(f, fieldnames=list(values[0]))
                w.writeheader()
                w.writerows(values)
    (args.out/"audit.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    print(len(rows), "comparisons,", len(ranking), "method scores")
    for label in meta["missing"]:
        print("missing:", label)


if __name__ == "__main__":
    main()
