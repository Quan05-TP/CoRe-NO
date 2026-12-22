"""Post-score audit of observation choices with the fixed analytic Average reader.

Run after verifying the official score archive. From the repository root:
python -Bm observatory.h13.value ../work/h13_data ../outputs/H13 OUTPUT_DIRECTORY

summary.csv compares the 50-reading pilot, every 75-reading plan, the recorded
policies, and two truth oracles per restricted menu. A constant oracle minimizes
mean trajectory RMSE on this panel. A trajectory oracle chooses once for each
case using its true change. Both are retrospective, unavailable at deployment
and limited to the stated reader and recorded menu. Plan IDs follow menu.ACTIONS.
matches.csv compares Active to changing exactly one factor while retaining
the other two. The enabled subset contains only cases where that factor changed.
Positive gains favor the named prediction over the reference. Lag 8 trades
recent samples for longer history at the same cost. Farthest is one spatial
control. None of these contrasts measures intrinsic information in a sensor.

RMSE is averaged after taking the root per trajectory. MSE pools all cells.
gain_pp divides the MSE difference by true mean squared change. Signs exclude
exactly zero targets. Zero predictions earn no sign credit. Cosine is pooled.
Group rows and oracle choices are descriptive. No labels are used to fit a
predictor. The only input files are the local curator test files and completed
score archive. Keep outputs separate from both. Run test_value for a synthetic
replay without any curator data.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from . import laws, menu, policy


FOLDERS = {"Acoustic": "acoustic", "RB": "convection", "Radiative": "radiative"}
SPACE, LONG, FIELD = np.asarray(menu.ACTIONS).T
MENUS = {"all": np.ones(len(SPACE), bool), "short": LONG == 0, "scalar": FIELD == 0,
         "short_scalar": (LONG == 0) & (FIELD == 0), "farthest": SPACE == 0}


def pilot_average(x):
    """Use the same three posterior statistics and FP32 boundaries as Average."""
    a = menu.select(x, menu.FIRST)
    scale = a.std(axis=1, keepdims=True).clip(1.e-8)
    z = ((a - a.mean(axis=1, keepdims=True)) / scale).astype("f4")
    params = laws.pilot()
    d, v, w, precision_z = laws.evidence(z, params)
    mean = (d * w[..., None]).sum(axis=1)
    # Last two scalar frames (20 readings) jointly omitted for consistency.
    hold = slice(30, 50)
    block = params[0][:, hold, hold]
    residual = np.linalg.solve(block, precision_z[:, :, hold].transpose(1, 2, 0))
    probe = (residual ** 2).mean(axis=1).T
    weights = w / (.03 + probe) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    checked = (d * weights[..., None]).sum(axis=1)
    conflict = ((d - mean[:, None]) ** 2 * w[..., None]).sum(axis=1)
    prior = (w * v) @ params[-2]
    remaining = (w * v) @ params[-1] + conflict
    shrink = mean * (1 - remaining / prior.clip(1.e-12)).clip(0, 1)
    features = np.stack([mean, checked, shrink], -1).astype("f4")
    return policy.aggregate(features) * scale


def predictions(x):
    """Predict every action without using the target or a fitted policy."""
    plans = []
    for k, coords in enumerate(menu.PLANS):
        z, scale = menu.normalize(menu.select(x, coords), np.full(len(x), k))
        features = laws.posterior(z.astype("f4"), k)[0].astype("f4")
        plans.append(policy.aggregate(features) * scale)
    return pilot_average(x), np.stack(plans, axis=1)


def rmse(p, y):
    return np.sqrt(np.mean((p - y) ** 2, axis=-1))


def percent(a, b):
    return 100 * a / b if b else ""


def cosine(p, y):
    den = np.linalg.norm(p) * np.linalg.norm(y)
    return np.sum(p * y) / den if den else ""


def contrast(p, ref, y):
    e, base = rmse(p, y), rmse(ref, y)
    mse, mse_ref = (e ** 2).mean(), (base ** 2).mean()
    true = y != 0
    hit, before = p * y > 0, ref * y > 0
    return dict(n=len(p), rmse=e.mean(), ref_rmse=base.mean(),
                rmse_gain_pct=percent(base.mean() - e.mean(), base.mean()),
                improved_pct=100 * np.mean(e < base),
                mse=mse, ref_mse=mse_ref, mse_drop=mse_ref - mse,
                mse_gain_pct=percent(mse_ref - mse, mse_ref),
                gain_pp=percent(mse_ref - mse, (y ** 2).mean()),
                sign_pct=percent(hit.sum(), true.sum()),
                sign_gain_pp=percent(hit.sum() - before.sum(), true.sum()),
                sign_changed_pct=percent(((np.sign(p) != np.sign(ref)) & true).sum(), true.sum()),
                cosine=cosine(p, y), ref_cosine=cosine(ref, y))


def attributes(ids):
    """Distribution of added readings. No extra action for the pilot."""
    if ids is None:
        return dict(plan="", sites="", lags="", field="", long_pct="", velocity_pct="",
                    moved_from_farthest_pct="")
    k = int(ids[0])
    same = np.all(ids == k)
    return dict(plan=k if same else "", sites=menu.NAMES[SPACE[k]] if same else "",
                lags=4 + 4 * LONG[k] if same else "", field=menu.FIELDS[FIELD[k]] if same else "",
                long_pct=100 * LONG[ids].mean(), velocity_pct=100 * (FIELD[ids] != 0).mean(),
                moved_from_farthest_pct=100 * (SPACE[ids] != 0).mean())


def oracles(errors, mask):
    ids = np.flatnonzero(mask)
    sub = errors[:, ids]
    constant = ids[sub.mean(0).argmin()]
    return np.full(len(errors), constant), ids[sub.argmin(1)]


def replace_one(ids, axis):
    lookup = {action: i for i, action in enumerate(menu.ACTIONS)}
    choices = np.asarray(menu.ACTIONS)[ids].copy()
    choices[:, axis] = 0
    return np.array([lookup[tuple(row)] for row in choices])


def analyze(task, pilot, plans, y, decisions):
    rows, matches, choices = [], [], []
    cases = np.arange(len(y))
    errors = rmse(plans, y[:, None])
    active = plans[cases, decisions["Active"]]

    def add(kind, name, ids):
        p = pilot if ids is None else plans[cases, ids]
        active_error = rmse(active, y).mean()
        rows.append(dict(task=task, kind=kind, name=name, readings=50 if ids is None else 75,
                         **attributes(ids), **contrast(p, pilot, y),
                         vs_active_pct=percent(active_error - rmse(p, y).mean(), active_error)))

    add("reference", "Pilot", None)
    for k in range(len(menu.PLANS)):
        add("plan", str(k), np.full(len(y), k))
    for name, ids in decisions.items():
        add("recorded", name, ids)
    for name, mask in MENUS.items():
        constant, best = oracles(errors, mask)
        add("constant_truth_oracle", name, constant)
        add("trajectory_truth_oracle", name, best)
        choices.extend(dict(task=task, index=i, restriction=name, active=decisions["Active"][i],
                            best_constant=constant[i], best_for_case=k,
                            pilot_rmse=rmse(pilot[i], y[i]),
                            active_rmse=errors[i, decisions["Active"][i]],
                            constant_rmse=errors[i, constant[i]], oracle_rmse=errors[i, k])
                       for i, k in enumerate(best))
    for axis, name in enumerate(("farthest", "short", "scalar")):
        ids = replace_one(decisions["Active"], axis)
        changed = ids != decisions["Active"]
        for subset, take in (("all", cases), ("enabled", cases[changed])):
            if len(take):
                matches.append(dict(task=task, reader="Average", policy="Active", replacement=name,
                                    subset=subset, changed=int(changed.sum()),
                                    **contrast(active[take], plans[take, ids[take]], y[take])))
    return rows, matches, choices


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_archive(root):
    audit = json.loads((root / "audit.json").read_bytes())
    seal = json.loads((root / "seal.json").read_bytes())
    if audit["pin"] != digest(root / "seal.json"):
        raise ValueError("prediction seal mismatch")
    for filename in ("inventory.json", "responses.json", "center.npz", "acquisition.csv"):
        actual = digest(root / filename)
        if audit["files"][filename] != actual:
            raise ValueError("score archive mismatch " + filename)
        if filename.endswith(".json") and seal["files"][filename] != actual:
            raise ValueError("source manifest mismatch")
    for module in (menu, laws, policy):
        path = Path(module.__file__)
        if seal["code"][path.name] != digest(path):
            raise ValueError("source differs from frozen reader " + path.name)
    return audit["pin"]


def read_panel(folder, root, task, records):
    path, label = folder / "test.npz", folder / "labels/test.npz"
    inv = json.loads((root / "inventory.json").read_bytes())
    responses = json.loads((root / "responses.json").read_bytes())
    if digest(path) != inv[task + ".test.npz"] or digest(label) != responses[task + ".npz"]:
        raise ValueError("unmatched score sources " + task)
    with np.load(path, allow_pickle=False) as data, np.load(label, allow_pickle=False) as truth:
        x, y = data["x"], menu.movement(truth["y"])
        group, block = data["group"], data["block"]
        if (x.shape != (64, 9, 3, 20, 20) or y.shape != (64, 16) or not np.isfinite(y).all()
                or not np.array_equal(group, truth["group"]) or x[..., 5:15, 5:15].any()):
            raise ValueError("invalid or reordered panel " + task)
    decisions = {key: np.full(len(y), -1) for key in menu.POLICIES}
    for row in records:
        if row["task"] != task:
            continue
        i, k = int(row["index"]), int(row["layout"])
        a = decisions[row["policy"]]
        if (not 0 <= i < len(y) or not 0 <= k < len(menu.PLANS) or a[i] != -1
                or (row["group"], row["block"]) != (group[i], block[i])):
            raise ValueError("unpaired decision")
        a[i] = k
    if any((ids < 0).any() for ids in decisions.values()):
        raise ValueError("missing recorded decision")
    return x, y, decisions


def replay(task, plans, y, decisions, archive):
    # Check each original trajectory and both training budgets, not just averages.
    peak = 0.
    for name, ids in decisions.items():
        expected = rmse(plans[np.arange(len(y)), ids], y)
        for budget in ("clock", "steps"):
            frozen = archive[f"{budget}.{task}.{name}.Average"]
            if frozen.shape != (8, len(y)) or not np.allclose(frozen, expected, rtol=1.e-6, atol=1.e-12):
                raise ValueError("Average mismatch " + task + "/" + name)
            peak = max(peak, float(np.max(abs(frozen - expected))))
    return peak


def run(data, root, out):
    if out.exists() or any(r.resolve() in out.resolve().parents for r in (root, data)):
        raise ValueError("choose a new output directory outside the official archives")
    pin = check_archive(root)
    with (root / "acquisition.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    tables = {"summary": [], "matches": [], "truth_oracles": []}
    peak = {}
    with np.load(root / "center.npz", allow_pickle=False) as archive:
        for task, folder in FOLDERS.items():
            x, y, decisions = read_panel(data / folder / "fast", root, task, records)
            pilot, plans = predictions(x)
            peak[task] = replay(task, plans, y, decisions, archive)
            results = analyze(task, pilot, plans, y, decisions)
            for rows, part in zip(tables.values(), results):
                rows.extend(part)
    out.mkdir(parents=True)
    for key, rows in tables.items():
        with (out / (key + ".csv")).open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    metadata = dict(analysis="post-hoc only, truth oracles are not deployable", pin=pin,
                    max_abs_average_rmse_difference=peak,
                    counts={k: len(v) for k, v in tables.items()},
                    source_sha256=digest(Path(__file__)))
    (out / "replay.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                                     encoding="utf8")
    print(metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.report, args.output)
