"""Adapters to the source-only historical fits and a coarse ensemble inverse."""
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from zero423.baselines import GeometryFNO
from zero423.episodes import standard
from zero423.followup import panel
from zero423.followup.spatial import Spatial
from zero423.intervention import air, fixed
from .baseline_operators import readings


def _lake(x):
    if x.shape[1:] != (91, 8):
        raise ValueError("Lake requires 90 daily rows + location")
    return torch.cat((x[:, :90], x[:, 90:, 2:5].expand(-1, 90, -1)), -1)


def _view(train, task):
    if train is None or len(train) < 2:
        raise ValueError("expert requires sparse source training cases")
    # Reconstruct the historical algorithms' layouts *only* from public fields
    # and the same sparse training labels made available to all competitors.
    tr = SimpleNamespace(n=len(train), name="train", task=task, mask=None)
    tr.x, tr.q, tr.y = (np.stack([sample[k] for sample in train]) for k in ("x", "q", "y"))
    if task in ("LDC", "HX"):
        if not np.array_equal(tr.q, np.broadcast_to(tr.q[0], tr.q.shape)):
            raise ValueError("historical spatial prior needs fixed anchor coordinates")
        tr.q = tr.q[0]
        tr.x = tr.x[..., :3 if task == "LDC" else 5]
    if task == "Lake":
        tr.task = "LK"
        tr.x = _lake(torch.as_tensor(tr.x)).numpy()
        # The level-only head does not use station IDs or paired examples.
    if task == "AR":
        if tr.x.shape[1] != 240:
            raise ValueError("panels require two ordered sides, 120 samples each")
        tr.x = np.pad(tr.x, ((0, 0), (0, 0), (0, 1)))
    tr.xm, tr.xs = standard(tr.x)
    tr.ym, tr.ys = standard(tr.y)
    keep = [0, 1] if task != "AR" else [0, 1, 2, 5, 6, 7]
    tr.xm[keep], tr.xs[keep] = 0., 1.
    tr.observations = lambda i: (tr.x[i] - tr.xm)/tr.xs
    return tr


def _normalize(phys, b):
    c = phys.size(-1)
    z = (phys - b["ymean"][:, None, :c])/b["ystd"][:, None, :c].clamp_min(1.e-8)
    return {"mean": F.pad(z, (0, 4-c))}


def _climate_features(x, q):
    # Public atmospheric history summaries interacting with a depth spline.
    mean = torch.cat([x[:, -j:, 2:6].mean(1) for j in (3, 10, 30, 60, 90)], 1)
    z = torch.cat((torch.ones_like(mean[:, :1]), mean, x[:, -1, 6:]), 1)
    d = q[..., 1:2]
    basis = torch.cat([d**p for p in range(4)] + [F.relu(d-t)**3 for t in (.2, .5, .75)], 2)
    return (basis.unsqueeze(-1)*z[:, None, None]).flatten(-2)


class Historical(nn.Module):
    def __init__(self, name, task, config, train):
        super().__init__()
        self.task, self.name = task, name
        tr = _view(train, task)
        for attr in ("xm", "xs", "ym", "ys"):
            self.register_buffer(attr, torch.as_tensor(getattr(tr, attr), dtype=torch.float32))
        if name == "ClimateRidge":
            feat = _climate_features(torch.as_tensor(tr.observations(slice(None))),
                                     torch.as_tensor(tr.q)).flatten(0, 1).double()
            target = torch.tensor(tr.y, dtype=torch.float64).reshape(-1, 1)
            alpha = {"A": 1.e-6, "B": 1.e-4, "C": 1.e-2}[config]
            P = feat.T @ feat + len(feat)*alpha*torch.eye(feat.size(1), dtype=feat.dtype)
            self.register_buffer("coef", torch.linalg.solve(P, feat.T @ target).float())
        elif name == "LakeDirect":
            self.model = fixed._Lake(tr, 128, False)
        elif name == "IDWRidge":
            # This historical comparator includes a residual network, not just ridge.
            self.model = Spatial(tr, simple=True)
        else:
            self.model = fixed.build(tr, 128, False)

    def forward(self, b):
        with torch.autocast(device_type=b["x"].device.type, enabled=False):
            x, q = b["x"].float(), b["q"].float()
            x = _lake(x) if self.task == "Lake" else x[..., :self.xm.numel()]
            x = (x-self.xm)/self.xs
            if self.name == "ClimateRidge":
                phys = _climate_features(x, q) @ self.coef
            else:
                phys = self.model(x, q)*self.ys + self.ym
            return _normalize(phys, b)


def _panel_predict(raw, xy, value, visible, query):
    # Retain the historical Hess-Smith contour and circulation prior. Replace
    # the old fixed 16-point observation matrix by one for the actual sites.
    p, z, speed, flow, gammas = panel.solve(raw)
    start, t, length = p
    centers = start + .5*length[..., None]*t
    s, v = panel._influence(p, centers, True)
    a, d = panel._combine(z, s, v, flow)
    gamma = gammas[:, 0]
    u = a + gamma[:, None, None]*d
    idx = torch.cdist(xy*xy.new_tensor([8., 4.]), centers).argmin(2)
    expected = ((1.-panel._dot(u, u))*.5).gather(1, idx)
    jac = -panel._dot(u, d).gather(1, idx)
    residual = value/speed[:, 0].square() - expected
    delta = panel.observable_update(residual, jac[..., None], precision=visible,
                                    nuisance=torch.ones_like(jac[..., None]), ridge=.5)
    corrected = gamma[:, None] + delta.clamp(-.2, .2)
    return panel.predict((p, z, speed, flow, corrected), query)[:, 0]


class Pressure(nn.Module):
    def __init__(self, name, train):
        super().__init__()
        tr = _view(train, "AR")
        self.direct = name == "PanelDirect"
        self.model = air.Transport(tr, 128, False) if self.direct else GeometryFNO(9, 4, 56)
        for attr in ("xm", "xs", "ym", "ys"):
            self.register_buffer(attr, torch.as_tensor(getattr(tr, attr), dtype=torch.float32))

    def forward(self, b):
        with torch.autocast(device_type=b["x"].device.type, enabled=False):
            x = b["x"].float()
            raw = F.pad(x[..., :7], (0, 2))
            y, valid = readings(b)
            mask = valid[..., 0].float()
            press = y[..., 0]*b["sstd"][:, :1] + b["smean"][:, :1]
            q = b["q"].float()
            pred = _panel_predict(raw.double(), b["sx"].double(), press.double(),
                                  mask.double(), q.double()).float()
            norm = (raw - self.xm)/self.xs
            if self.direct:
                # The old plume has exactly sixteen reference sites. Interpolate
                # only revealed pressures to those sites (cardinal if coincident).
                d2 = ((x[:, 7::15, None, :2]-b["sx"][:, None])**2).sum(-1)
                weight = mask[:, None]/(d2+1.e-12)
                total = weight.sum(-1)
                norm[:, 7::15, 7] = (total > 0).float()
                norm[:, 7::15, 8] = (weight*press[:, None]).sum(-1)/total.clamp_min(1.e-12)
            else:
                idx = torch.cdist(b["sx"].float(), x[..., :2]).argmin(2)
                count = norm[..., 7].scatter_add_(1, idx, mask)
                norm[..., 8].scatter_add_(1, idx, y[..., 0])
                norm[..., 8] /= count.clamp_min(1)
                norm[..., 7].clamp_max_(1)
            nu = self.model(norm, q)[..., 3:4]*self.ys[3] + self.ym[3]
            return _normalize(torch.cat((pred, nu), -1), b)


class CoarseDA(nn.Module):
    """Linear Bayesian update using a low-resolution physical prior ensemble.

    Randomness is fixed across all masks, queries and splits. No case index,
    latent seed, true channel/path, or truth-resolution field is accepted.
    """
    def __init__(self, task, config):
        super().__init__()
        self.task, self.count = task, {"A": 16, "B": 32, "C": 64}[config]
        self.register_buffer("seeds", torch.randint(1, 2**31-1, (self.count//2,)))
        self.bank = OrderedDict()

    def _ensemble(self, drive):
        from .twins import solve
        key = drive.tobytes()
        if key not in self.bank:
            sims = [solve(self.task, seed, drive, n=16, layout=2, world=world)
                    for seed in self.seeds.tolist() for world in (0, 1)]
            f, y = (torch.from_numpy(np.stack(x).astype(np.float32)) for x in zip(*sims))
            self.bank[key] = (f.permute(0, 3, 1, 2), y)
            if len(self.bank) > 128:
                self.bank.popitem(last=False)
        self.bank.move_to_end(key)
        return self.bank[key]

    @torch.no_grad()
    def forward(self, b):
        with torch.autocast(device_type=b["q"].device.type, enabled=False):
            sims = [self._ensemble(x) for x in b["x"][:, :, 2].float().cpu().numpy()]
            f, y = (torch.stack(x).to(b["q"].device) for x in zip(*sims))
            t = y.shape[-1]
            B, e = f.shape[:2]
            query = b["q"][:, None].expand(-1, e, -1, -1).flatten(0, 1)
            u = F.grid_sample(f.flatten(0, 1), 2*query[:, :, None]-1, padding_mode="border",
                              align_corners=False).squeeze(-1).mT.unflatten(0, (B, e))
            sy, observed = readings(b)
            y = (y - b["smean"][:, None, None, :t])/b["sstd"][:, None, None, :t].clamp_min(1.e-6)
            sigma = .1  # normalized observation and discretization uncertainty
            scale = observed[..., :t].float()/sigma
            residual = ((sy[..., :t] - y.mean(1))*scale).flatten(1).unsqueeze(-1)
            designs = ((y - y.mean(1, keepdim=True))*scale[:, None]).flatten(2)/(e-1)**.5
            mat = torch.eye(e, device=y.device) + designs @ designs.mT
            factor = torch.linalg.cholesky(mat)
            coeff = torch.cholesky_solve(designs @ residual, factor)
            basis = (u-u.mean(1, keepdim=True)).flatten(2)/(e-1)**.5
            update = (basis.mT @ coeff).reshape_as(u[:, 0])
            var = torch.linalg.solve_triangular(factor, basis, upper=False).square().sum(1)
            result = _normalize(u.mean(1)+update, b)
            c = u.shape[-1]
            var = var.view_as(u[:, 0])/b["ystd"][:, None, :c].square().clamp_min(1.e-12)
            result["var"] = F.pad(var.clamp_min(1.e-4), (0, 4-c), value=1.)
            return result
