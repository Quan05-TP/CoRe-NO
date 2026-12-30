"""CPU regression tests. No measured fields, trained weights or network access."""
import numpy as np
import torch
from torch import nn
from reach53.horizon_forecast import kernels
from . import hull70 as h, decision70 as d, exterior70 as ex, serving70 as serve
from . import ask70 as ask, fields70 as fields, book70 as b


class StandIn(nn.Module):
    def forward(self, x):
        return x[..., :16] - x[..., 16:32]


def bounds():
    p, w = h.grid()
    assert (len(p), len(w)) == (16, 91)
    assert torch.equal(w[:len(p)], p)
    assert (w >= 0).all()
    torch.testing.assert_close(w.sum(1), torch.ones(len(w)))
    # Normalize after lifting the stored uniform 1/5 from binary32.
    p, w = p.double(), w.double()
    p, w = p / p.sum(1, True), w / w.sum(1, True)
    v = torch.randn(97, h.K, 16, dtype=torch.double)
    v[:, 1] = 0.
    v[:3] *= 1.e-9
    y = torch.randn_like(v[:, 0])
    y[:16] = v[:16, 0]
    y[:3] = 0.
    q, t = h.truth(v, y, p)
    r, _ = h.truth(v, y, w)
    assert (r.abs() <= 1. + 2.e-12).all()
    assert ((t @ w.T).amax(1) <= r + 2.e-12).all()
    assert (r <= q[:, :h.K] @ w.T + 2.e-12).all()
    assert (r <= q.amin(1, True) + 2. + 2.e-12).all()
    # The training plane omits the nonnegative smoothing intercept.
    delta = q - (t * p).sum(-1)
    slack = 1.e-7 / h.radius(v)
    assert (delta >= -2.e-12).all() and (delta <= slack + 2.e-12).all()
    slopes = t - (t * p).sum(-1, True) + q[..., None]
    assert ((slopes @ w.T).amax(1) <= r + 2.e-12).all()
    torch.testing.assert_close((slopes * p).sum(-1), q)


def gradients():
    row = torch.randn(53, h.INPUT + 16)
    for k in h.HEADS:
        net = h.Hull(k)
        loss = h.objective(net, row)
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in net.parameters())
        pred, info, w, q, t = net.compute(row[:, :h.INPUT])
        torch.testing.assert_close(w.sum(-1), torch.ones(len(row)))
        assert (w >= 0.).all() and pred.isfinite().all() and info.isfinite().all()
        torch.testing.assert_close((t * net.probes).sum(-1), q)
    row = torch.randn(47, d.FEATURES + d.A + 1)
    for k in d.STRATEGIES:
        net = d.Decision(k)
        loss = d.objective(net, row)
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in net.parameters())


@torch.no_grad()
def information():
    base = StandIn()
    no = h.Hull("NoPast")
    model = h.Hull("Tangent")
    for g in b.GAPS:
        m = b.prices("Cavity", g)["unique_history"]
        history = torch.randn(3, m)
        x, y = b.data.gather(history, g)
        choices = torch.as_tensor(fields.locations(g)[2])
        assert (choices[:, :27] == choices[0, :27]).all()
        q = torch.randn(3, int(choices.max()) + 1)
        pilot = q[:, choices[0, :27]][:, None]
        actual = d.explain(g, x, y, pilot, base)
        for name in ("PilotMLP", "NoProxy"):
            net = d.Decision(name)
            for fast in (True, False):
                action = serve.decision(net, g, x, y, pilot, base, fast)
                assert torch.equal(action, net.scores(actual[:, 0]).argmax(-1))
        for trial in range(2):
            q2 = torch.randn_like(q)
            q2[:, choices[0, :27]] = pilot[:, 0]
            z = ask.create(g, history, q2, torch.randn_like(y[:, 0]), base, model)
            torch.testing.assert_close(z[:, :d.FEATURES], actual[:, 0], rtol=2.e-5, atol=1.e-5)
        for a in range(6):
            packets = torch.randn(3, 3, 75)
            unit, s = ex.packet(packets, g, a)
            arr = unit[..., :75].reshape(-1, 75).double().numpy()
            old = kernels(arr, ex.design(g)[a])["AKR"] * s.reshape(-1, 1).numpy()
            new = ex.krige(packets, g, a).reshape(-1, 16).numpy()
            np.testing.assert_allclose(old, new, atol=2.e-6, rtol=1.e-4)
            z, u, aux = ex.encode(g, a, x[:, :, a], y, packets, base)
            other = torch.randn_like(packets)
            other[:, 0] = packets[:, 0]
            z2, u2, _ = ex.encode(g, a, x[:, :, a], y, other, base)
            torch.testing.assert_close(z[:, 0], z2[:, 0])
            torch.testing.assert_close(u[:, 0], u2[:, 0])
            alt, _, aux2 = ex.encode(g, a, x[:, :, a], -y, packets, base)
            fast, fu = serve.fast(base, g, a, packets)
            for v in (z, alt):
                torch.testing.assert_close(no(v.flatten(0, 1))[0], no(fast.flatten(0, 1))[0])
            torch.testing.assert_close(fu, u)
            # A side's history-fitted proxy predictions cannot use that side's labels.
            rows = torch.arange(32).reshape(4, 2, 4)[:, 0].reshape(-1)
            y2 = y.clone()
            y2[:, rows] += 10.
            check = ex.support(g, a, x[:, :, a], y2, packets, base)[0]
            torch.testing.assert_close(check[:, rows], aux[0][:, rows])
            assert not torch.equal(aux[0][:, :, 3:], aux2[0][:, :, 3:])


if __name__ == "__main__":
    torch.manual_seed(7086)
    bounds()
    gradients()
    information()
    print("H70 CPU checks passed: geometry, gradients, pilot isolation, cross-fit, AKR, fast paths")
