"""Direction-resolved signed reconstructions, with separate modal risk estimates."""
import torch
from torch import nn
from torch.nn import functional as F
from .frames import Reader, risk, bands, split, objective_pair

INTERNAL = ("Lift", "NoProduct", "EnergyOnly", "GatedOdd")
ABLATIONS = ("SingleHead", "NoOrder", "Last", "Uniform", "NoCoords", "FlatLoss")
NOMINEE = "Reach"
METHODS = (NOMINEE,) + INTERNAL + ABLATIONS


def dense(d, mid, out):
    return nn.Sequential(nn.Linear(d, mid), nn.LayerNorm(mid), nn.SiLU(), nn.Linear(mid, out))


class Update(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.signed = nn.Linear(d, d, bias=False)
        self.invariant = nn.Sequential(nn.Linear(2*d, d), nn.LayerNorm(d), nn.SiLU())
        self.gate = dense(2*d, d, d)

    def forward(self, x, h, kind):
        dx = self.signed(x)
        prod = (dx*x).asinh()
        if kind == "NoProduct":
            prod = prod * 0.
        elif kind == "EnergyOnly":
            prod = dx.square().log1p()
        ctx = self.invariant(torch.cat([h, prod], -1))
        shared = h.mean(1, True).expand_as(h)
        gate = self.gate(torch.cat([ctx, shared], -1)).tanh()
        return x + dx * gate, h + ctx


def decompose(out, basis):
    """Orthogonal DC, x and y slopes, then the residual on each global chart."""
    c = out @ basis[:, :3]
    smooth = c[..., :, None] * basis[:, :3].T
    fine = out - smooth.sum(-2)
    return torch.cat([smooth, fine[..., None, :]], dim=-2)


class Reach(Reader):
    def __init__(self, kind="Reach", d=192):
        super().__init__()
        assert kind in METHODS
        self.kind = kind
        self.direct = kind in INTERNAL or kind == "SingleHead"
        if kind == "GatedOdd":
            # Capacity matched nonlinear antisymmetrized comparator.
            self.body = nn.Sequential(nn.Linear(304, 512), nn.LayerNorm(512), nn.SiLU(),
                                      nn.Linear(512, 1024), nn.GLU(), nn.LayerNorm(512),
                                      nn.Linear(512, 48))
            return
        self.raw = nn.Linear(513, d, bias=False)
        self.line = nn.Linear(36, d, bias=False)
        self.state = nn.Sequential(nn.Linear(2*d + 79, d), nn.LayerNorm(d), nn.SiLU())
        self.first, self.second = Update(d), Update(d)
        self.local = nn.Linear(d, 48, bias=False)
        self.free = nn.Linear(d, 48, bias=False)
        if self.direct:
            self.score = dense(d, 96, 48)
        else:
            self.low = nn.Linear(d, 9, bias=False)
            self.score = dense(d, 96, 12)
            self.register_buffer("swap_index", torch.tensor([0, 2, 1, 3]), persistent=False)
            # Scores for longitudinal/transverse slopes have to rotate
            # into the global x and y axes before pooling.
            import numpy as np
            from .frames import frames
            self.register_buffer("swap", torch.as_tensor(np.abs(frames()[:, 0, 1]).astype("f")),
                                 persistent=False)
        self.error = dense(2*d + 18, 160, 27)

    def combine(self, charts, logits):
        return (logits.softmax(1) * charts).sum(1)

    def directional(self, z, m, code, time):
        p = self.public
        if self.kind == "NoOrder":
            # Retain the temporal mean and third central moment. Use no time differences
            # in either the inputs or the normalizer (see estimate).
            n = m.sum(1, True).clamp_min(1.)
            raw = z[:, :5]
            center = raw.sum(1, True) / n
            residual = (raw - center) * m
            moment = (residual.pow(3).sum(1, True)/n).asinh()
            z = torch.cat([center.expand(-1, 5, -1), moment.expand(-1, 4, -1)], 1)
        v, meta, edge, line = p.orient(z, m, code, time)
        if self.kind == "NoCoords":
            meta = torch.cat((meta[:, :, :50] * 0., meta[:, :, 50:]), 2)
        if self.kind == "GatedOdd":
            paired = torch.cat((torch.cat((v, meta), -1), torch.cat((-v, meta), -1)), 0)
            pos, neg = self.body(paired).chunk(2)
            value = p.undo(((pos-neg) * .5).view(len(z), 8, 3, 16)).mean(1)
            return value, None
        x = self.raw(torch.cat((v, edge), -1))
        a = self.line(line)
        prod = a.square().log1p() if self.kind == "EnergyOnly" else (x*a).asinh()
        h = self.state(torch.cat([x.square().log1p(), prod, meta], -1))
        u, c = self.first(x, h, self.kind)
        w, e = self.second(u, c, self.kind)
        full = self.free(w) + self.local(a * (1. + e.tanh()))
        charts = p.undo(full.view(len(z), 8, 3, 16))
        if self.direct:
            y = self.combine(charts, p.undo(self.score(e).view_as(charts)))
        else:
            # Learn DC/slopes independently of the high-pass residual.
            low = self.low(w).view(len(z), 8, 3, 3) @ p.unit[:, :3].T
            coarse = p.undo(low)
            parts = decompose(charts, p.unit)
            base = decompose(coarse, p.unit)
            parts = torch.cat([base[..., :3, :], parts[..., 3:, :]], dim=-2)
            score = self.score(e).reshape(len(z), 8, 3, 4)
            s = self.swap[None, :, None, None]
            score = score * (1.-s) + score.index_select(-1, self.swap_index) * s
            if self.kind == "Uniform":
                score = 0. * score
            weight = score.softmax(1)
            y = (parts * weight[..., None]).sum(1).sum(2)
            charts = parts.sum(-2)
        # Calibration training sees detached diagnostics, never test labels.
        with torch.no_grad():
            disagreement = bands(charts.detach() - y.detach()[:, None], p.unit).mean(1)
            size = bands(y.detach(), p.unit)
            aux = torch.cat([disagreement.flatten(1), size.flatten(1)], 1).log1p()
            features = torch.cat([e.mean(1), e.square().mean(1).log1p(), aux], 1)
        return y, self.error(features).view(len(z), 3, 3, 3)

    def estimate(self, packet, valid=None):
        z, m, code, time, scale = self.public(packet, valid, self.kind == "Last")
        if self.kind == "NoOrder":
            # Exact permutation invariance, even in the output scale.
            scale = scale / (time[:, 3:4] * 4.).exp()[:, :, None]
            time = torch.cat((time[:, :3], torch.zeros_like(time[:, 3:])), 1)
        y, conf = self.directional(z, m, code, time)
        return y, scale, conf

    def loss(self, batch):
        pred, s, conf = self.estimate(batch[:, :77])
        labels = batch[:, 77:].reshape(-1, 3, 16)
        target, fitted = objective_pair(labels, pred, s)
        full = risk(target, fitted)
        if conf is None:
            return full.mean()
        with torch.no_grad():
            # Risk calibration is conditional on *observed* scale, not the
            # training weight, which cannot be computed at deployment.
            y2 = bands(labels/s, self.public.unit)
            e2 = bands(labels/s-pred.detach(), self.public.unit)
            logerr = (e2+1.e-6).log().clamp(-12., 9.)
            advantage = ((y2-e2)/(y2+e2+1.e-5)).clamp(-1., 1.)
            success = (e2 < y2).float()
        odds, gain, logvar = conf.unbind(-1)
        supervise = (F.binary_cross_entropy_with_logits(odds, success) +
                     F.mse_loss(gain.tanh(), advantage) + .12*F.smooth_l1_loss(logvar, logerr))
        if ((self.kind in INTERNAL and not hasattr(self, "variant")) or self.kind == "FlatLoss"
                or getattr(self, "variant", "") in ("BridgeFlat", "PathFlat", "FlowLoss")):
            main = full.mean()
        else:
            yy = split(target)[1]
            pp = split(fitted)[1]
            # Per-example robust relative shape error matters when the mean
            # is large. The lower scale bound limits the gradient near zero.
            shape = risk(yy, pp)
            height = (yy.square().mean(-1) + .025).sqrt()
            mix = shape * (.5 + .5 / height)
            main = (.64 * full + .36 * mix).mean()
        return main + .024 * supervise
