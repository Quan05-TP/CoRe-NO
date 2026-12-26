"""Descriptive falsification test using the H38 simulators and H27-31."""

import csv
import numpy as np
import torch
from . import source, orbit
from pulse38.pilot import measure


def operations(p, stat, y, k, tag):
    rows = []
    for key in dict.fromkeys(k):
        mask = k == key
        for method, value in p.items():
            z = value[mask]
            row = dict(phase=tag, panel=key, method=method, **measure(y[mask], z, key))
            risk = row["error"]
            row.update(claim="", worst="", gap="", outcome="", improved="", reference="")
            if method.startswith("Joint"):
                ref = method[5:]
                s = p[ref][mask] if ref in p else 0.
                assert ref == "Hold" or ref in p
                a = np.linalg.norm(y[mask] - s, axis=-1) / 4.
                b = np.linalg.norm(y[mask] - z, axis=-1) / 4.
                assert np.isclose(risk, b.mean())
                lo, emp, gap = (stat[q + ref][mask].ravel() for q in ("lower", "empirical", "gap"))
                assert np.all(lo >= 0) and np.all(lo <= emp + 1.e-10) and np.all(gap >= -1.e-10)
                scale = 100. / row["hold"]
                row.update(claim=scale*lo.mean(), worst=scale*emp.mean(),
                           gap=scale*gap.mean(), outcome=scale*(a-b).mean(),
                           improved=np.mean(b < a), reference=ref)
            rows.append(row)
    return rows


def audit(path, history, bank, dest):
    x, y, k, f = source.load(bank)
    X, Y, K = source.history(history)
    rows = []
    for label, truth, names in (("hist", Y, K), ("sim", y[f==2], k[f==2])):
        with np.load(path / ("orbit_"+label+".npz"), allow_pickle=False) as a:
            p = {j:a[j] for j in a if a[j].shape == truth.shape}
            stats = {j:a[j] for j in a if j not in p}
        assert all(np.isfinite(v).all() for v in [*p.values(), *stats.values()])
        rows.extend(operations(p, stats, truth.astype(float), names, label))
    with dest.open("x", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({key:format(float(v), ".10g") if isinstance(v, (float, np.floating)) else v
                     for key, v in r.items()} for r in rows)


@torch.no_grad()
def run(path, history, device="cuda"):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    x, y, k, f = source.load(path/"control.npz")
    X, Y, K = source.history(history)
    def move(x):
        return torch.as_tensor(x, device=device)
    data = orbit.Library.build(move(x[f==0]), move(y[f==0]))
    for label, query in (("hist", X), ("sim", x[f==2])):
        p, stats = orbit.run(data, move(query), big=768)
        raw = {j:v.cpu().numpy() for j,v in {**p, **stats}.items()}
        with (path/("orbit_"+label+".npz")).open("xb") as stream:
            np.savez(stream, **raw)
