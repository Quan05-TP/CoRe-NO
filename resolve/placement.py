"""Trace sensor design using unconditional component risks before reading data.

For a fixed law the criterion is the predictive variance under a diffuse
intercept. Remove one site, condition on the remaining 70 readings, then
add each proposed five-frame site via a five-dimensional Schur complement.
The target nugget is included as in latent.bank. These are law-aware kriging
risks. Trace itself uses a mixture and shrinkage, so its actual error is a
separate empirical question.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evolve import panel
from latent import bank


OLD = np.argwhere(panel.MASK)
outside = ~panel.MASK.copy()
outside[5:15, 5:15] = False
NEW = np.argwhere(outside)
PATCH = np.indices((10, 10)).reshape(2, -1).T + 5


def _coords(sites, times):
    return np.column_stack((np.repeat(sites, len(times), axis=0), np.tile(times, len(sites))))


def _index(x, y):
    delta = x[:, None] - y
    return (delta[..., 0]+19)*39*13 + (delta[..., 1]+19)*13 + delta[..., 2]+6


def _base(k, c, noise, rho):
    gain = bank._condition(k, c)[0]
    var = 1.+noise + (gain*(k@gain-2*c)).sum(0)
    d = gain[:, 1::2]-gain[:, ::2]
    diff = c[:, 1::2]-c[:, ::2]
    change = 2*(1.+noise-rho) + (d*(k@d-2*diff)).sum(0)
    return gain, np.array([var.mean(), change.mean()])


def _add(k, c, cross, site, target, noise, rho):
    # Kriging errors for the additional site and target are correlated.
    # The site's residual has zero unknown mean. Conditioning the target
    # on that residual subtracts a positive semidefinite term.
    gain, baseline = _base(k, c, noise, rho)
    inv = np.linalg.inv(k)
    u = inv.sum(0)
    b = cross @ inv + (1 - cross @ u)[:, None] * (u/u.sum())
    block = b.reshape(-1, 5, len(k))
    residual = site + block @ (block @ k-2*cross.reshape(block.shape)).transpose(0, 2, 1)
    residual = .5*(residual + residual.transpose(0, 2, 1))
    # k @ gain - c is spatially constant in its first dimension.
    cov = (target-cross@gain+(k@gain-c).mean(0)).reshape(-1, 5, 200)
    coeff = np.linalg.inv(residual) @ cov
    field = (coeff*cov).sum(1).mean(1)
    change = ((coeff[:, :, 1::2]-coeff[:, :, ::2]) *
              (cov[:, :, 1::2]-cov[:, :, ::2])).sum(1).mean(1)
    return baseline - np.column_stack((field, change))


def risks():
    obs = _coords(OLD, range(-4, 1))
    add = _coords(NEW, range(-4, 1))
    dst = _coords(PATCH, [1, 2])
    lookup = np.mgrid[-19:20, -19:20, -6:7].reshape(3, -1).astype(float)
    oo, od = _index(obs, obs), _index(obs, dst)
    ao, ad = _index(add, obs), _index(add, dst)
    aa = _index(add[:5], add[:5])
    for values, noise, _ in bank._laws(lookup):
        rho = values[aa[1, 0]]
        k = values[oo] + noise*np.eye(75)
        c, cross, target = values[od], values[ao], values[ad]
        site = values[aa] + noise*np.eye(5)
        base = _base(k, c, noise, rho)[1]
        scores = [base]
        for i in range(len(OLD)):
            keep = np.flatnonzero(np.arange(75)//5 != i)
            scores.append(_add(k[np.ix_(keep, keep)], c[keep], cross[:, keep],
                               site, target, noise, rho))
        yield np.vstack(scores)


def positions(index):
    mask = panel.MASK.copy()
    if index:
        i, j = divmod(index-1, len(NEW))
        mask[tuple(OLD[i])] = False
        mask[tuple(NEW[j])] = True
    return mask


def design():
    risk = np.stack(list(risks()))
    if risk.shape != (44, 4276, 2) or not np.isfinite(risk).all() or risk.min() <= 0:
        raise ArithmeticError("invalid prior risks")
    ratio = risk / risk[:, :1]
    worst = ratio.max((0, 2))
    mean = ratio.mean((0, 2))
    choices = dict(ring=0, minimax=int(worst.argmin()), mean=int(mean.argmin()),
                   forced=int(worst[1:].argmin()+1))
    out = {}
    for label, idx in choices.items():
        mask = positions(idx)
        out[label] = dict(index=idx, worst=float(worst[idx]), mean=float(mean[idx]),
                          removed=np.argwhere(panel.MASK & ~mask).tolist(),
                          added=np.argwhere(mask & ~panel.MASK).tolist(),
                          field_mean=float(ratio[:, idx, 0].mean()),
                          change_mean=float(ratio[:, idx, 1].mean()))
    return out


def predict(x, mask):
    if mask.shape != (20, 20) or mask.sum() != 15 or mask[5:15, 5:15].any():
        raise ValueError("invalid observation geometry")
    z = x[:, :, mask].astype(float)
    mu = z[:, -1:].mean(2, keepdims=True)
    scale = np.sqrt(((z-mu)**2).mean((1, 2), keepdims=True)).clip(1.e-8)
    q = np.zeros(x.shape, dtype=np.float32)
    q[:, :, mask] = (z-mu)/scale
    original = panel.MASK.copy()
    try:
        panel.MASK[:] = mask
        mean = bank.predict(q)[0]
    finally:
        panel.MASK[:] = original
    return (mean*scale+mu).astype("f4").astype(float)


def evaluate(work, designs):
    from chronos.report import _blocks
    source = Path(bank.__file__).parent / "results"
    rows = []
    for h, sub in zip(("H3", "H4", "H5"), ("latent_raw", "latent_fourth", "latent_fifth")):
        hashes = json.loads((source/h/"seal.json").read_bytes())["sources"]
        with (source/h/"report/Trace/detail.csv").open() as f:
            previous = {(r["task"], r["metric"]): float(r["error"])
                        for r in csv.DictReader(f) if r["comparison"] == "external"}
        for task in panel.TASKS:
            path = work / sub / (task + ".test.npz")
            if panel.sha(path) != hashes[path.name]:
                raise ValueError("unexpected held-out archive")
            with np.load(path, allow_pickle=False) as z:
                x = z["x"]
                predictions = {d["index"]: predict(x, positions(d["index"]))
                               for d in designs.values()}
                y = z["y"].astype(float)
                ids = z["group"].tolist()
            groups = _blocks(task, ids) if task == "RB" else np.arange(len(ids))
            n = len(np.unique(groups))
            bootstrap = np.random.default_rng(8314).multinomial(n, np.full(n, 1/n), 10000)[:, groups]
            for endpoint in ("errors", "change"):
                def err(p):
                    residual = p-y
                    if endpoint == "change":
                        residual = np.diff(residual, axis=1)
                    return np.sqrt((residual**2).mean((1, 2)))
                old = err(predictions[0])
                if not np.isclose(old.mean(), previous[task, endpoint], rtol=1e-5, atol=1e-8):
                    raise ValueError((h, task, endpoint, old.mean(), previous[task, endpoint]))
                for name, d in designs.items():
                    new = err(predictions[d["index"]])
                    low, high = np.quantile(100*(1-(bootstrap@new)/(bootstrap@old)), [.025, .975])
                    rows.append(dict(panel=h, task=task, metric=endpoint, choice=name,
                                     index=d["index"], trajectories=len(y), blocks=n,
                                     rmse=new.mean(), ring=old.mean(),
                                     gain_pct=100*(1-new.mean()/old.mean()), lo95=low, hi95=high))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    choices = design()
    args.out.mkdir(exist_ok=True, parents=True)
    result = dict(choices=choices, laws=44, endpoints=["field", "change"], swaps=4275,
                  criterion="worst ratio across all 88 kriging risks, unchanged allowed",
                  diagnostics=["mean ratio across 88", "forced swap with smallest worst ratio"])
    with (args.out / "sites.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    rows = evaluate(args.work, choices)
    with (args.out / "sites.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
