"""Paired analysis of the independently seeded CH families after model freeze.

Only the base-grid field comparison of Unified with PastNP on all families
is primary. All other comparisons, including response errors and the
warmup-input sensitivity check, are exploratory. No training imports.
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

# The production generator in blind._cases and blind._collect uses this order
# for the paired_error_mse_by_family array as well as its transport metadata.
FAMILIES = [f"test-{name}-blind-{start+i}"
            for name, start in (("id", 9415000), ("ood", 9425000)) for i in range(16)]
SUBSETS = {"all": slice(None), "id": slice(0, 16), "ood": slice(16, 32)}
PAST = ("PastNP", "PastCF", "PastP", "PastS")
HEIGHT = {"test": 32, "test_2x": 64, "test_4x": 128, "test_pre": 32}
CONTROLS = {"Blind": "no_response", "Shifted": "shifted_response",
            "NoGate": "ungated", "PastNP": "historical_validation"}


def _response(view, thermal):
    """Use family MSE for differences between the two commands in each pair."""
    stats.check(thermal["view"] == view and thermal["height"] == HEIGHT[view]
                and thermal["pre_only"] == (view == "test_pre"), "wrong CH diagnostic view")
    if view == "test_pre":
        stats.check(thermal["sensor_response_pair_rms"] == 0., "nonidentical warmup histories")
    values = np.array(thermal["paired_error_mse_by_family"], float)
    stats.check(values.shape == (32,) and np.isfinite(values).all()
                and (values >= 0).all(), "invalid response array")
    signals = []
    for label, section in SUBSETS.items():
        if label == "all":
            rmse = thermal["paired_response_error_rms"]
            signal = thermal["paired_field_signal_rms"]
        else:
            sub = thermal[label]
            stats.check(sub["families"] == 16, "wrong family count")
            rmse = sub["response_rmse"]
            signal = sub["response_signal_rms"]
        stats.check(np.isclose(np.sqrt(values[section].mean()), rmse, rtol=2e-6, atol=1e-14)
                    and np.isfinite(signal) and signal >= 0, "response diagnostics mismatch")
        signals.append(signal)
    stats.check(np.isclose(signals[0], np.sqrt(np.mean(np.square(signals[1:]))),
                           rtol=2e-6, atol=1e-14), "inconsistent response signal")
    return values, np.asarray(signals)


def _load(raw, missing):
    data, signals = {}, {}
    units = None
    for view in HEIGHT:
        methods = raw.get(view, {})
        if not methods:
            missing.append(view)
            continue
        for name in (*PAST, "Unified", "Blind", "Shifted", "NoGate"):
            if name not in methods:
                missing.append(view + "/" + name)
        for name, blocks in sorted(methods.items()):
            if not isinstance(blocks, dict) or set(blocks) != set(stats.SEEDS):
                missing.append(view + "/" + name + ": incomplete seeds")
                continue
            fields, responses = [], []
            for s in stats.SEEDS:
                block = blocks[s]
                field = stats.read_score(block, FAMILIES, units)
                stats.check(field.shape == (32, 1), "expected one field")
                if units is None and block["error"] > 0:
                    units = np.asarray(block["physical_rmse"])/block["error"]
                    stats.check((units > 0).all(), "nonpositive physical scale")
                fields.append(field[:, 0])
                if "thermal" in block:
                    response, signal = _response(view, block["thermal"])
                    stats.check(np.allclose(signals.setdefault(view, signal), signal,
                                            rtol=2e-6, atol=1e-14), "response signal changed")
                    responses.append(response)
            data[view, "field", name] = np.stack(fields)
            if len(responses) == len(stats.SEEDS):
                data[view, "response", name] = np.stack(responses)
            else:
                missing.append(view + "/" + name + ": incomplete command diagnostics")
    if "test" in signals and "test_pre" in signals:
        stats.check(np.allclose(signals["test"], signals["test_pre"], rtol=2e-6, atol=1e-14),
                    "changed targets in warmup sensitivity")
    return data, signals


def _comparisons(data):
    for view in HEIGHT:
        for metric in ("field", "response"):
            key = (view, metric, "Unified")
            if key not in data:
                continue
            for other in data:
                if other[:2] != key[:2] or other == key:
                    continue
                role = CONTROLS.get(other[2], "historical" if other[2] in PAST else "new")
                yield key, other, role
    for key in data:
        pre = ("test_pre", *key[1:])
        if key[0] == "test" and pre in data:
            yield key, pre, "warmup_sensitivity"


def analyze(blob, new_sha256=None, draws=10000, seed=20261215):
    stats.check(draws > 1 and seed >= 0, "invalid bootstrap settings")
    digest = stats.digest(blob)
    stats.check(new_sha256 is None or digest == new_sha256.lower(), "ZIP hash mismatch")
    missing = []
    meta = dict(sha256=digest, draws=draws, bootstrap_seed=seed, missing=missing,
                verified_generation_metadata=False,
                status="unavailable", primary_available=False,
                primary="Unified vs PastNP, base-grid field, all 32 families.",
                units="Field errors use training-SD units. Response errors use physical units.",
                interval="95% paired group percentile. Conditional on the three trained seeds. "
                         "The all-family comparison preserves 16 ID and 16 OOD initial states.",
                interpretation="Positive gains favor candidate. The warmup check replaces sensor "
                               "readings at inference, a shifted-input sensitivity check. "
                               "A response-to-signal ratio above one loses to predicting zero change.")
    with ZipFile(io.BytesIO(blob)) as z:
        if "state.json" in z.namelist():
            meta["job_phase"] = stats.decode(stats.member(z, "state.json")).get("phase")
        if "blind.json" not in z.namelist():
            missing.append("blind.json")
            return [], meta
        doc = stats.decode(stats.member(z, "blind.json"))
        if not isinstance(doc, dict) or not doc.get("CH"):
            missing.append("blind.json/CH")
            return [], meta
        if "blind_provenance.json" in z.namelist():
            info = stats.decode(stats.member(z, "blind_provenance.json"))
            families = info["family_records"]
            stats.check(info["task"] == "CH" and info["evaluation_only"] and not info["smoke"]
                        and info["initial_families"] == 32 and list(families) == FAMILIES
                        and set(info["splits"]) == set(HEIGHT)
                        and all(families[k]["seed"] == int(k.split("-")[-1])
                                and 0 <= families[k]["heat_error"] < 1.e-10 for k in FAMILIES),
                        "CH production provenance mismatch")
            meta["verified_generation_metadata"] = True
    data, signals = _load(doc["CH"], missing)
    pairs = list(_comparisons(data))
    if not pairs:
        return [], meta
    rows = []
    # Identical family resamples across candidates, command errors and grids.
    ix = {k: i for i, k in enumerate(data)}
    values = np.stack([a.mean(0) for a in data.values()], 1)
    bs = {s: stats.paired_draws(values[SUBSETS[s]], draws, [seed, j])
          for j, s in enumerate(("id", "ood"))}
    bs["all"] = (bs["id"]+bs["ood"])/2
    for a, b, role in pairs:
        view, metric, method = a
        for j, (sub, sl) in enumerate(SUBSETS.items()):
            primary = (view, metric, sub, method, b[2], b[0]) == (
                "test", "field", "all", "Unified", "PastNP", "test")
            rec = stats.contrast(data[a][:, sl], data[b][:, sl], bs[sub][:, ix[a]], bs[sub][:, ix[b]])
            signal = signals[view][j] if metric == "response" else None
            ratio = rec["candidate_rmse"]/signal if signal else None
            rows.append(dict(task="CH", view=view, reference_view=b[0], height=HEIGHT[view],
                             subset=sub, metric=metric, role=role, primary=primary,
                             candidate=method, reference=b[2], signal_rmse=signal,
                             response_to_signal=ratio, **rec))
    # One primary. Report separate family-wise adjusted exploratory p-values.
    primary = [r for r in rows if r["primary"]]
    extra = [r for r in rows if not r["primary"]]
    stats.holm(primary, 1)
    stats.holm(extra, len(extra))
    meta.update(primary_available=bool(primary), status="partial" if missing else "complete",
                rows=len(rows), exploratory_tests=len(extra),
                p_values="Centered two-sided bootstrap on paired family MSE differences. "
                         "Holm adjustment across available exploratory comparisons separately.")
    return rows, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sha256")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    rows, meta = analyze(args.new.read_bytes(), args.sha256, args.draws, args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"blind_comparisons.csv").open("w", encoding="utf8", newline="") as f:
        if rows:
            table = csv.DictWriter(f, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
    (args.out/"blind_audit.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")
    print(meta["status"], len(rows), "comparisons, primary available:", meta["primary_available"])
    for name in meta["missing"]:
        print("missing", name)


if __name__ == "__main__":
    main()
