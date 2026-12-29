"""Post-seal decision audit. Re-evaluate one fixed policy with every reader.

Keep the empirically matched design specific to seed, panel, gap, and
resampled set of clusters. All six actions use identical budgets. Only
the hindsight lower bound is allowed to choose using the true response.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from .aperture import NAMES, GAPS
from .aperture_fit import CLOCKS
from .gradient_study import DESIGN, POLICIES, PICKS, CONTRAST, PRNG, UNITS, PANELS
from .horizon_reduce import configure, rows
from .horizon_stats import design, DRAWS
from .horizon_report import table
from .frontier_audit import summarize
from .evaluate import await_fit

METHODS = DESIGN.readers
ACTIONS = (PICKS[0],) + NAMES + ("Uniform", "Matched", "Hindsight")
TAGS = ("all", "4", "8", "14")


def allocations(raw, rate, audited):
    assert raw.ndim == 5 and rate.shape == raw.shape[:4]
    assert raw.shape[-2:] == (len(NAMES), len(METHODS))
    assert audited.shape == raw.shape[:3] + (len(POLICIES),)
    assert np.isin(rate, (0, 1)).all() and (rate.sum(-1) == 1).all()
    chosen = (raw * rate[..., None]).sum(3, keepdims=True)
    matched = (raw * rate.mean(2, keepdims=True)[..., None]).sum(3, keepdims=True)
    a = np.concatenate((chosen, raw, raw.mean(3, keepdims=True),
                        matched, raw.min(3, keepdims=True)), axis=3)
    # The original Hindsight and all original decision risks use Gradient.
    np.testing.assert_allclose(a[..., 0], audited[..., [POLICIES.index(k) for k in ACTIONS]],
                               rtol=2.e-12, atol=2.e-12)
    return a


def check_zero(a, y):
    # The six individual losses, the selected one and their minimum are
    # exact. Summing six rounded floats or frequencies is not a bitwise
    # identity. Only the two expectations allow ordinary roundoff.
    z = a[..., METHODS.index("Zero")]
    expected = np.broadcast_to(y[None, None, :, None], z.shape)
    for k in (0, 1, 2, 3, 4, 5, 6, 9):
        np.testing.assert_array_equal(z[..., k], expected[..., k])
    eps = np.finfo(np.float64).eps
    np.testing.assert_allclose(z[..., 7:9], expected[..., 7:9], atol=0., rtol=16*eps)
    diff = np.abs(z[..., 7:9]-expected[..., 7:9])
    return float((diff / np.maximum(expected[..., 7:9], np.finfo(np.float64).tiny)).max())


def sample(root, p, tick, keep, seal):
    items = []
    for i in range(8):
        folder = root / "reduce59a" / tick / str(i)
        doc = ar.get(folder / "unit.json")
        assert doc["seal"] == seal
        z = ar.load(folder / (p + ".npz"), doc["cost"][p])
        if i == 0:
            y, units = z["target"][:, 0], z["unit"]
        assert np.array_equal(y, z["target"][:, 0]) and np.array_equal(units, z["unit"])
        items.append((z["full"][keep, :, :, :, 0], z["freq"][keep], z["policy"][keep, :, :, 0]))
        del z
    r, f, w = map(np.stack, zip(*items))
    a = allocations(r, f, w)
    print("zero_roundoff", p, check_zero(a, y), flush=True)
    return a, f, y, units


def export(p, tick, tag, x):
    a, e, u, m, h = (x[:, ACTIONS.index(k)] for k in
                     (PICKS[0], "Even", "Uniform", "Matched", "Hindsight"))
    metrics = dict(even=e, policy=a, matched=m, hindsight=h, matching=m-a,
                   preference=e-m, net=e-a, opportunity=e-h, benefit_over_uniform=u-a)
    np.testing.assert_allclose(metrics["matching"] + metrics["preference"], metrics["net"], atol=2.e-12)
    assert (e-h).min() > -1.e-9 and (a-h).min() > -1.e-9
    for name, v in metrics.items():
        lo, hi = np.quantile(v[9:], [.025, .975], axis=0)
        for j, reader in enumerate(METHODS):
            yield dict(tick=tick, subset=tag, panel=p, reader=reader, metric=name, value=v[0, j],
                       lo=lo[j], hi=hi[j], positive=int((v[1:9, j] > 0).sum()))


def run(root, out, slot, seal):
    configure()
    assert slot in range(8) and torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name()
    tick, tag = CLOCKS[slot // 4], TAGS[slot % 4]
    keep = list(range(len(GAPS))) if tag == "all" else [GAPS.index(int(tag))]
    b = design(DRAWS, PRNG, count=8, sizes=dict(zip(PANELS, UNITS)))
    records = []
    combined = dict.fromkeys(CONTRAST, 0.)
    for j, p in enumerate(PANELS):
        x = summarize(b, p, *sample(root, p, tick, keep, seal))
        records.extend(export(p, tick, tag, x))
        for key in combined:
            combined[key] = combined[key] + CONTRAST[key][j] * x
        print(tick, p, tag, flush=True)
    for k, x in combined.items():
        records.extend(export(k, tick, tag, x))
    f = out / f"stage{slot}.csv"
    rows(f, records)
    ar.put(f.with_suffix(".json"), dict(seal=seal, hash=ar.stamp(f)))
    print("end", slot, flush=True)


def collect(out, seal):
    records = []
    for i in range(8):
        await_fit(out / f"lane{i}.log", i, timeout=9800)
        tag = f"stage{i}"
        doc = ar.get(out / (tag + ".json"))
        assert doc["seal"] == seal
        records.extend(table(out, tag, doc["hash"]))
    assert len(records) == 8 * (len(PANELS) + len(CONTRAST)) * len(METHODS) * 9
    rows(out / "values.csv", records)
    ar.put(out / "audit.json", dict(seal=seal, effects=ar.stamp(out / "values.csv"),
                                    draws=DRAWS, prng=PRNG, methods=METHODS, policies=ACTIONS))
    print("complete", len(records), ar.stamp(out / "audit.json"), flush=True)


if __name__ == "__main__":
    op, home, split, lock, seal = sys.argv[1:]
    root = Path(home)
    for file, sha in (("split59a/manifest.json", split), ("orders59a/locked.json", lock),
                      ("fore59a/sealed.json", seal)):
        assert ar.stamp(root / file) == sha
    dst = root / "effects59a"
    if op == "collect":
        collect(dst, seal)
    else:
        run(root, dst, int(op), seal)
