"""Exploratory neighborhoods in normalized observation space.

We align each training history to a query over sign and reflection,
then form three probability laws of potential query responses. The
alternative kernels, full local regression, and conservative choices
share the same training pairs and use no adjacent test windows.
"""
from dataclasses import dataclass
import math
import torch
from . import symmetry as S, minor as M


@dataclass
class Library:
    views: tuple
    labels: torch.Tensor
    symmetric: torch.Tensor
    scale: torch.Tensor
    copies: int

    @classmethod
    def build(cls, x, y, mirror=True):
        px, py = S.perms(x.device)
        u, d = S.split(x)
        count = 4 if mirror else 1
        rows = torch.cat([u[:, i] for i in px[:count]])
        targets = torch.cat([(y[:, i].double() / (d*4).clamp_min(1.e-24)) for i in py[:count]])
        v, h = S.views(rows)
        scale = h[:len(x)].std(dim=0).clamp_min(.32)
        return cls(v, targets, h / scale, scale, count)

    def lookup(self, x, k=64, penalty=.14, level=.7):
        # One orientation per source index even on a locally symmetric patch.
        u, d = S.split(x)
        v, h = S.views(u)
        z = h / self.scale
        descriptor = self.symmetric[:len(self.symmetric)//self.copies]
        ds = torch.cdist(z, descriptor).square() / z.size(1)
        d0 = torch.cat([ds] * self.copies, 1)
        y, weight, kernels, diagnostics = [], [], [], {}
        for j, (q, a) in enumerate(zip(v, self.views)):
            sim = q @ a.T
            dist = (1.-sim.abs()).clamp_min(0.) + penalty*d0
            if self.copies > 1:
                dist, branch = dist.view(len(x), self.copies, -1).min(1)
            vals, ix = dist.topk(k, largest=False)
            if self.copies > 1:
                ix = ix + branch.gather(1, ix)*len(descriptor)
            sign = sim.gather(1, ix).sign()
            atoms = self.labels[ix] * sign[..., None]
            # Fixed relative bandwidth, not chosen on outcomes of a query.
            temp = (vals[:, -1:] - vals[:, :1]).clamp_min(.001)*level
            wt = (-(vals-vals[:, :1])/temp).double().softmax(-1)
            y.append(atoms)
            weight.append(wt)
            kernels.append((q.double(), a[ix].double() * sign[..., None]))
            diagnostics[f"distance{j}"] = vals[:, :1]
            diagnostics[f"effective{j}"] = 1. / wt.square().sum(1, True)
        return d, torch.stack(y, 1), torch.stack(weight, 1), kernels, diagnostics


def geometric(y, w, iterations=20):
    """Smoothed iterations for the empirical geometric median."""
    z = (y * w[..., None]).sum(1, keepdim=True)
    for _ in range(iterations):
        v = w / (y - z).norm(dim=-1).clamp_min(1.e-9)
        z = ((v / v.sum(-1, True))[..., None] * y).sum(1, keepdim=True)
    return z.squeeze(1)


def ridge(y, q, a, w, penalty=.03):
    # Regularize around the weighted local mean, with an unpenalized intercept.
    mean = w[:, None] @ a
    base = w[:, None] @ y
    A = (a - mean) * w.sqrt()[..., None]
    b = (y - base) * w.sqrt()[..., None]
    I = torch.eye(A.size(1), device=A.device, dtype=A.dtype)
    L = torch.linalg.cholesky_ex(A @ A.transpose(1, 2) + penalty*I)[0]
    c = torch.cholesky_solve(b, L)
    return (base + ((q[:, None]-mean) @ A.transpose(1, 2)) @ c).squeeze(1)


def moments(y, w):
    b, n, k = w.shape
    g, m, h = M.moments(y.flatten(0, 1), w.reshape(b*n, 1, k))
    return g.reshape(b, n, -1), m.reshape(b, n), h.reshape(b, n)


def predict(found, robust=True):
    d, y, w, kernels, stats = found
    n = y.size(1)
    pooled = y.flatten(1, 2)
    mix = w.flatten(1) / n
    mean = (y*w[..., None]).sum(2)
    out = dict(Mean=mean.mean(1), Median=geometric(pooled, mix))
    slope = []
    for i, (q, a) in enumerate(kernels):
        slope.append(ridge(y[:, i], q, a, w[:, i]))
        out["Mean"+str(i)] = mean[:, i]
        out["Ridge"+str(i)] = slope[-1]
    out["Ridge"] = torch.stack(slope, 1).mean(1)
    gm = moments(y, w)
    out["Tangent"] = M.support(*gm, torch.full_like(gm[-1], 1./n))[0]
    if robust:
        # Re-evaluate the residual law around alternative reference choices.
        for base in ("Hold", "Mean", "Ridge", "Median"):
            ref = out.get(base, torch.zeros_like(out["Mean"]))
            delta = y - ref[:, None, None]
            x, lo, hi, lam = M.solve(*(gm if base=="Hold" else moments(delta, w)), steps=12, refine=8)
            out["Joint"+base] = ref + x
            stats["lower"+base] = lo*d
            stats["gap"+base] = (hi-lo)*d
            gain = (delta.norm(dim=-1) - (delta - x[:, None, None]).norm(dim=-1))
            stats["empirical"+base] = ((gain*w).sum(-1)).amin(-1, True)*d
    return {k:a*d*4 for k, a in out.items()}, stats


def concat(rows):
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0]}


@torch.no_grad()
def run(data, query, batch=256, big=2048, k=64, penalty=.14, level=.7, robust=True):
    ps, ds = [], []
    for part in query.split(big):
        look = [data.lookup(x, k, penalty, level) for x in part.split(batch)]
        combine = lambda j: torch.cat([a[j] for a in look])
        kernels = [tuple(torch.cat(v) for v in zip(*rows)) for rows in zip(*(a[3] for a in look))]
        out, diag = predict((combine(0), combine(1), combine(2), kernels,
                             concat([a[4] for a in look])), robust=robust)
        assert torch.isfinite(torch.stack(list(out.values()))).all()
        ps.append(out)
        ds.append(diag)
    return concat(ps), concat(ds)
