"""Aggregate completed Response rows. The validation path reads only fit receipts."""
import csv
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


_DIMS = ("task", "layer", "view", "support", "track", "budget", "domains")
_DRAWS = 4096


def _number(value):
    x = float(value)
    if not 0 <= x < math.inf:
        raise ValueError("expected a finite nonnegative measurement")
    return x


def _panel(p):
    groups = {}
    for g in p["groups"]:
        key = g["group"]
        if key in groups or not key or g["n"] <= 0 or g["points"] < g["n"]:
            raise ValueError("duplicate or invalid independent group")
        groups[key] = (g["n"], g["points"], _number(g["rmse"]))
    if (not groups or len(groups) != p["n_groups"]
            or sum(g[0] for g in groups.values()) != p["n_objects"]):
        raise ValueError("inconsistent panel counts")
    ordered = sorted(groups.items())
    layout = tuple((key, n, points) for key, (n, points, _) in ordered)
    errors = np.asarray([g[-1] for _, g in ordered])
    if not math.isclose(_number(p["rmse"]), errors.mean(), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("panel is not the equal-weight group mean")
    return layout, errors


def _bootstrap(delta, frozen):
    # delta has paired seed rows and independent group columns. Each group
    # resample is shared across all seeds and each seed draw across all groups.
    s, g = delta.shape
    rng = np.random.default_rng(129)
    seed_draw = rng.integers(s, size=(_DRAWS, s))
    means = delta.mean(axis=1)
    intervals = {}
    def ci(name, draws):
        lo, hi = np.quantile(draws, [.025, .975])
        intervals[name+"_lo"] = float(lo)
        intervals[name+"_hi"] = float(hi)
    if s > 1:
        ci("seed", means[seed_draw].mean(axis=1))
    if frozen and g > 1:
        chunks = []
        for start in range(0, _DRAWS, 128):
            idx = rng.integers(g, size=(128, g))
            chunks.append(delta[:, idx].mean(axis=2).T)
        sampled = np.vstack(chunks)
        ci("group", sampled.mean(axis=1))
        if s > 1:
            ci("crossed", np.take_along_axis(sampled, seed_draw, axis=1).mean(axis=1))
    # Conditional on the observed groups. An exact two-sided seed sign test
    # of median zero avoids treating objects as independent training repeats.
    pos, neg = int((means > 0).sum()), int((means < 0).sum())
    n = pos + neg
    intervals["p_seed"] = min(1., 2*sum(math.comb(n, k) for k in range(min(pos, neg)+1))/2**n)
    return intervals


def _holm(pairs):
    tested = sorted((p for p in pairs if "p_seed" in p), key=lambda p: p["p_seed"])
    adjusted = 0.
    for i, p in enumerate(tested):
        adjusted = max(adjusted, min(1., (len(tested)-i)*p["p_seed"]))
        p["p_holm"] = adjusted
        p["family_size"] = len(tested)


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _collect(rows, out, frozen):
    groups = defaultdict(lambda: defaultdict(dict))
    costs = []
    ids = set()
    freeze = None
    for row in rows:
        key = row["id"]
        name = row.get("arm", row["model"])
        if not key or "/" in key or "\\" in key or key in ids:
            raise ValueError("invalid or duplicate fit id")
        ids.add(key)
        d = _read(out/"done"/(key+".json"))
        spec = hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (d["id"] != key or d["spec_sha256"] != spec or d.get("failed")
                or any(row[k] != d[k] for k in ("task", "model", "track", "budget"))
                or int(row["seed"]) != d["seed"]):
            raise ValueError("fit receipt mismatch "+key)
        budget, seed = row["budget"], int(row["seed"])
        seconds, cap = _number(d["seconds"]), _number(row["seconds"])
        if (d["cap_seconds"] != cap or d["steps"] != d["updates"]
                or not 0 <= d["steps"] <= int(row["steps"]) or not 0 < d["checks"] <= int(row["validation_count"])
                or (budget == "steps" and d["params"] and d["steps"] != int(row["steps"]))
                or not math.isclose(d["overrun_seconds"], max(0., seconds-cap), abs_tol=1.e-6)):
            raise ValueError("invalid budget receipt "+key)
        cost = dict(id=key, task=row["task"], track=row["track"], budget=budget,
                    model=row["model"], arm=name, seed=seed, seconds=seconds, cap_seconds=cap)
        for k in ("steps", "best_step", "setup_seconds", "overrun_seconds", "checks",
                  "requested_checks", "params", "peak_bytes", "val_K0", "val_K16"):
            cost[k] = d[k]
        costs.append(cost)
        policy = (int(row["steps"]) if budget == "steps" else cap,
                  int(row.get("batch_size", 8)), int(row["validation_count"]),
                  int(row.get("val_cases", 128)), int(row.get("support_count", 16)))

        def insert(task, layer, view, support, layout, errors):
            cell = (task, layer, view, support, row["track"], budget, ",".join(row["domains"]))
            panel = groups[cell][name]
            if seed in panel:
                raise ValueError(f"duplicate arm/seed panel {cell} {name} {seed}")
            panel[seed] = (layout, errors, policy, cost)

        if not frozen:
            for view in ("K0", "K16"):
                support = int(row.get("support_count", 16)) if row["track"] in ("transfer","heldout") else 0
                layout = tuple(sorted((t, v["n"]) for t, v in d["by_domain"].items()))
                if {t for t, _ in layout} != set(row["domains"]):
                    raise ValueError("validation domains mismatch "+key)
                insert(row["task"], "source_macro", view, support, layout,
                       np.array([_number(d["val_"+view])]))
            continue
        score = _read(out/"scored"/(key+".json"))
        if freeze is None:
            freeze = score["freeze_sha256"]
        if (not freeze or score["freeze_sha256"] != freeze or score["sha256"] != d["sha256"]
                or score["spec_sha256"] != spec or score["id"] != key or score["seed"] != seed
                or any(score[k] != row[k] for k in ("model", "task", "track"))):
            raise ValueError("score receipt mismatch "+key)
        if {p["task"] for p in score["panels"]} != set(row["targets"]):
            raise ValueError("missing or unexpected target "+key)
        supports = (0,16,64) if row["track"] in ("transfer","heldout") else (0,)
        panels = {(p["task"],p["layer"],p["support"],p["view"],p["k"]) for p in score["panels"]}
        expected = set()
        for task, layer in {(p["task"],p["layer"]) for p in score["panels"]}:
            views = (("K0",0),)
            if task in ("AR","CY","Darcy","Transport"):
                views += (("K16",16),("K16_shuffle",16))
            expected.update((task,layer,k,view,sites) for k in supports for view,sites in views)
        if panels != expected:
            raise ValueError("missing or unexpected view or support count "+key)
        for p in score["panels"]:
            insert(p["task"], p["layer"], p["view"], p["support"], *_panel(p))
    if not groups:
        raise ValueError("no panels to summarize")
    return groups, costs


def _aggregate(groups, frozen):
    summary, pairs = [], []
    for cell, arms in sorted(groups.items()):
        dims = dict(zip(_DIMS, cell))
        response = arms.get("Response")
        for name, arm in sorted(arms.items()):
            seeds = sorted(arm)
            vals = [float(arm[s][1].mean()) for s in seeds]
            costs = [arm[s][3] for s in seeds]
            stable = len({arm[s][0] for s in seeds}) == 1
            base = dict(**dims, arm=name, n_seeds=len(seeds), seeds=",".join(map(str,seeds)),
                        n_groups=len(arm[seeds[0]][0]) if frozen and stable else None,
                        exploratory=not frozen or len(seeds)<3 or dims["view"]=="K16_shuffle")
            summary.append(dict(**base, rmse=float(np.mean(vals)) if stable else None,
                                seed_sd=float(np.std(vals, ddof=1)) if stable and len(vals)>1 else None,
                                mean_seconds=float(np.mean([c["seconds"] for c in costs])),
                                mean_steps=float(np.mean([c["steps"] for c in costs])),
                                overrun_seconds=sum(c["overrun_seconds"] for c in costs),
                                status="ok" if stable else "different groups across seeds"))
            if name == "Response" and len(arms)>1:
                continue
            pair = dict(**base, status="unpaired")
            pairs.append(pair)
            if name == "Response":
                pair["reason"] = "missing competitor"
            elif not response:
                pair["reason"] = "missing Response"
            elif set(arm) != set(response):
                pair["reason"] = "different seed sets"
            elif not stable or any(arm[s][0] != response[s][0] for s in seeds):
                pair["reason"] = "different groups or observation counts"
            elif any(arm[s][2] != response[s][2] for s in seeds):
                pair["reason"] = "different exposure or validation policy"
            else:
                delta = np.stack([response[s][1]-arm[s][1] for s in seeds])
                pair.update(status="paired", reason="", delta=float(delta.mean()),
                            **_bootstrap(delta, frozen))
    if frozen:
        _holm(pairs)
    return summary, pairs


def _write(folder, name, text):
    path = folder/name
    tmp = folder/(name+".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def _report(rows, out, frozen):
    out = Path(out)
    groups, costs = _collect(rows, out, frozen)
    summary, pairs = _aggregate(groups, frozen)
    folder = out/"report"
    folder.mkdir(exist_ok=True)
    names = ("summary","comparisons","costs") if frozen else (
        "validation","validation_comparisons","validation_costs")
    for label, data in zip(names, (summary,pairs,costs)):
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for item in data for k in item)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        _write(folder, label+".csv", f.getvalue())
    lines = ["# Frozen field scores" if frozen else "# Exploratory source validation only", "",
             f"{len(costs)} fits used {sum(c['seconds'] for c in costs):.2f} summed fit seconds. "
             f"Total cap overrun was {sum(c['overrun_seconds'] for c in costs):.2f} seconds.", "",
             "Differences are normalized RMSE for Response minus each named arm. "
             "Panel costs repeat across views. Costs by unique fit are in "+names[2]+".csv.", ""]
    if frozen:
        lines.extend(["Each independent group receives equal weight. CSV intervals are unadjusted "
                      "95% percentiles from 4096 paired bootstrap draws over groups, seeds, and both "
                      "crossed axes where available. Two-sided seed sign tests omit ties and condition "
                      "on observed groups. Holm adjustment covers all paired panels together. "
                      "Fewer than three seeds and shuffled views are exploratory.", ""])
    else:
        lines.extend(["K0 and K16 use the same checkpoint selected on source-domain macro K16. "
                      "Intervals in CSV use paired training seeds only. No frozen fields are scored.", ""])
    lines.extend(["| Task | Layer | View | Support | Track | Budget | Arm | Seeds | RMSE | Difference | Mean s |",
                  "|---|---|---|---:|---|---|---|---|---:|---:|---:|"])
    index = {tuple(p[k] for k in (*_DIMS,"arm")):p for p in pairs}
    for r in summary:
        pair = index.get(tuple(r[k] for k in (*_DIMS,"arm")), {})
        diff = f"{pair['delta']:+.6g}" if "delta" in pair else pair.get("reason", "reference")
        value = f"{r['rmse']:.6g}" if r["rmse"] is not None else r["status"]
        lines.append("| "+" | ".join(str(r[k]) for k in (*_DIMS[:-1],"arm","seeds"))
                     +f" | {value} | {diff} | {r['mean_seconds']:.2f} |")
    _write(folder, names[0]+".md", "\n".join(lines)+"\n")
    return dict(summary=summary, comparisons=pairs, costs=costs)


def generate(rows, out):
    return _report(rows, out, True)


def validation(rows, out):
    return _report(rows, out, False)
