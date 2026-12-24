"""Secondary paired descriptions of already released cluster arrays.

Use no field, query, model artifact or simulation bank. This summary does
not change the preregistered test or fit a correction. Expanded controls
may use either fixed acquisition rule or the blind estimator's rule.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


ANALYTIC = ("Hold", "Trace", "TraceJ0", "GP", "Ridge", "Nystrom",
            "Neighbors", "Adaptive", "FullAKR", "SupportRidge", "SupportKRR",
            "SupportAKR", "BoundedAKR")
NETWORKS = ("MLP", "DeepONet", "SHRED", "AdaptiveLinear", "FNO", "UNet",
            "Attention", "Set", "Direct.FNO", "Direct.UNet", "Direct.DeepONet",
            "Direct.SHRED", "Direct.MLP", "Adapted.Recurrent", "Adapted.Voronoi",
            "Adapted.Grounded")
PRIOR = ("Flow.Free", "Flow.Joint", "Dispatch.NoLaw", "Opening.Free", "Opening.Kinetic",
         "Dual.Free", "Dual.Transfer", "Arrival.Fixed", "Arrival.Joint",
         "Passage.Fixed", "Passage.Rigid", "Caustic.Joint", "Shelter.Joint",
         "Rim.Joint", "Transfer.Joint")
START = ("Wave-Layer", "Wave-Gauss", "Forced")
SPECS = {
    21: (START + ("Volume", "Damped"), (1/6, 1/6, 1/4, 1/4, 1/6), 83),
    22: (START + ("Volume", "Elastic", "Turbulent"), (1/6,)*6, 83),
    23: (START, (.25, .25, .5), 53),
}
SALT = 924771
BOOT = 10000


def groups(names):
    """Fixed families across trials. Use only methods actually included."""
    def part(allowed):
        return tuple(i for i, v in enumerate(names) if i and v in allowed)
    ans = dict(Hold=part(("Hold",)), Trace=part(("Trace",)),
               neural=part(NETWORKS), analytic=part(ANALYTIC),
               conventional=part(NETWORKS + ANALYTIC),
               lineage=part(PRIOR), all=tuple(range(1, len(names))))
    if any(len(ids) == 0 for ids in ans.values()):
        raise ValueError("empty family")
    return ans


def columns(names, designs):
    """Names and comparison indices for arrays flattened across designs."""
    m = len(names)
    if len(set(names)) != m or len(designs) != 3 or designs[0] != "pilot":
        raise ValueError("roster")
    titles = [d + "::" + n for d in designs for n in names]
    comps = []
    for family, idx in groups(names).items():
        for i, label in enumerate([*designs, "expanded"]):
            if i < 3:
                primary = i*m
                rivals = np.array(idx) + primary
            else:
                primary = 0
                rivals = np.concatenate([np.array(idx) + j*m for j in range(3)])
                # Only the full expansion also includes the primary on a fixed design.
                if family == "all":
                    rivals = np.arange(1, len(titles))
            comps.append((family, label, primary, rivals))
    return titles, comps


def gain(a, b):
    return 100. * (1. - a / np.maximum(1.e-25, b))


def from_file(path, trial):
    info = json.loads((path / "design.json").read_bytes())
    f = path / "cluster.npz"
    if info["sha"] != hashlib.sha256(f.read_bytes()).hexdigest():
        raise ValueError("cluster digest")
    with np.load(f, allow_pickle=False) as d:
        names = d["names"].tolist()
        designs = d["design" if trial == 23 else "routes"].tolist()
        budgets = d["work" if trial == 23 else "checkpoints"].tolist()
        seeds = d["seeds"].tolist()
        seal = "seal" if trial == 23 else "hash"
        if (str(d[seal]) != info[seal] or names != info["readers"] or
                names[0] != info["primary" if trial == 23 else "nominee"] or
                seeds != info["seeds"] or designs != info["designs"] or
                budgets != info["budgets"]):
            raise ValueError("design")
        order, mass, count = SPECS[trial]
        if (len(names) != count or len(seeds) != 8 or len(set(seeds)) != 8 or
                len(budgets) != 2 or len(groups(names)["analytic"]) != 13 or
                len(groups(names)["neural"]) != (6 if trial == 23 else 16)):
            raise ValueError("scope")
        costs = {k: d[k] for k in order}
        for k, a in costs.items():
            if (a.ndim != 5 or a.shape[:-1] != (2, 3, count, len(seeds)) or
                    a.shape[-1] < 2 or not np.isfinite(a).all() or (a < 0).any()):
                raise ValueError(("risk array", k))
    return names, designs, budgets, np.asarray(mass), costs


def evaluate(values, comps):
    """Loss matrix [..., flat reader]. Select competitors inside each draw."""
    return np.stack([gain(values[..., own], values[..., rivals].min(-1))
                     for _, _, own, rivals in comps], -1)


def paired(cell, comps, shared, draws, block=128):
    """Common seed and group draws for all checkpoint, design, method pairs."""
    b, d, m, s, n = cell.shape
    flat = np.ascontiguousarray(cell.reshape(b, d*m, s, n))
    reduced = flat.mean(-2).reshape(-1, n)
    results = []
    for i in range(0, len(draws), block):
        w = draws[i:i+block]
        fixed = (w @ reduced.T).reshape(-1, b, d*m)
        t = (w @ flat.reshape(-1, n).T).reshape(-1, b, d*m, s)
        joint = np.einsum("xbms,xs->xbm", t, shared[i:i+block])
        results.append(np.stack([evaluate(z, comps) for z in (fixed, joint)], axis=1))
    return np.concatenate(results)


def fractions(rng, reps, count):
    return rng.multinomial(count, np.full(count, 1./count), size=reps) / count


def point(cell, comps):
    z = cell.mean(-1).reshape(len(cell), -1, cell.shape[-2])
    return evaluate(z.mean(-1), comps), z


def margins(cell, comps, titles):
    """Decompose a gap by cluster after fixing the mean-risk competitor.

    The statistic is descriptive only. Bootstrap intervals independently
    reselect that competitor and are reported in a separate column.
    """
    b, d, m, s, n = cell.shape
    out = {}
    for j, z in enumerate(cell.reshape(b, d*m, s, n)):
        mean = z.mean((1, 2))
        for p, (_, _, own, ids) in enumerate(comps):
            champion = ids[np.argmin(mean[ids])]
            by_group = z[champion].mean(0) - z[own].mean(0)
            by_seed = z[ids].mean(-1).min(0) - z[own].mean(-1)
            # Gain dropping each independent cluster. Reselect each time.
            minus = (z.sum(2, keepdims=True) - z).mean(1) / (n - 1)
            deletion = gain(minus[own], minus[ids].min(0))
            out[j, p] = dict(rival=titles[champion], risk=mean[own],
                             min_other=mean[champion], seeds_won=int((by_seed > 0).sum()),
                             clusters=n, clusters_won=int((by_group > 0).sum()),
                             clusters_tied=int((by_group == 0).sum()),
                             delete_lo=deletion.min(), delete_hi=deletion.max())
    return out

def describe(names, designs, budgets, mass, costs, reps=BOOT):
    titles, comps = columns(names, designs)
    s = next(iter(costs.values())).shape[-2]
    rng = np.random.default_rng(SALT)
    shared = fractions(np.random.default_rng(SALT + 37), reps, s)
    rows = []
    seen = 0.
    for (panel, cell), weight in zip(costs.items(), mass, strict=True):
        est, _ = point(cell, comps)
        boot = paired(cell, comps, shared, fractions(rng, reps, cell.shape[-1]))
        if not seen:
            avg = np.zeros_like(est)
            avgboot = np.zeros_like(boot)
        avg += weight * est
        avgboot += weight * boot
        seen += weight
        rows.append((panel, est, boot, margins(cell, comps, titles)))
    if abs(seen - 1.) > 1.e-12:
        raise ValueError("weights")
    rows.append(("macro", avg, avgboot, {}))
    for panel, estimate, boot, extras in rows:
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        for j, budget in enumerate(budgets):
            for p, (family, design, own, ids) in enumerate(comps):
                extra = extras.get((j, p), {})
                # A macro interval is a separate summary, not a conjunction.
                positive = min(estimate[j, p], lo[0, j, p], lo[1, j, p]) > 0.
                yield dict(primary=names[0], budget=budget, design=design,
                           panel=panel, family=family, rivals=len(ids),
                           gain_pct=estimate[j, p], fixed_low=lo[0, j, p],
                           fixed_high=hi[0, j, p], joint_low=lo[1, j, p],
                           joint_high=hi[1, j, p], both_positive=int(positive),
                           all_seeds=int(extra["seeds_won"] == s) if extra else "",
                           **extra)


def verify(path, results):
    with (path / "main.csv").open(encoding="utf8", newline="") as fp:
        refs = {(r["panel"], r["budget"], r["design"]): float(r["gain_pct"])
                for r in csv.DictReader(fp)}
    seen = set()
    for row in results:
        if row["family"] != "all":
            continue
        k = row["panel"], row["budget"], row["design"]
        if k in seen or abs(refs[k] - row["gain_pct"]) > 1.e-9:
            raise ArithmeticError(k)
        seen.add(k)
    if seen != set(refs):
        raise ArithmeticError("comparison keys")


def write(path, results):
    with path.open("x", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=tuple(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=int, choices=SPECS)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    results = list(describe(*from_file(opts.path, opts.trial)))
    verify(opts.path, results)
    write(opts.output, results)
    for r in results:
        if r["design"] == "pilot" and r["panel"] == "macro":
            print(r["budget"], r["family"], *(round(r[t], 4)
                  for t in ("gain_pct", "joint_low", "joint_high")))


if __name__ == "__main__":
    main()
