"""Guaranteed common reduction in mean vector norm across local source laws.

All fields below use Euclidean coordinates. For spatial RMS divide
16-cell vectors by four before this interface. The reference can differ
between queries, but is common to all candidate laws of a query.
"""
import torch


def values(direction, mass, curvature, x):
    # direction (batch, laws, dimension), mass/curvature (batch, laws)
    norm = x.norm(dim=-1, keepdim=True)
    return (x[:, None] * direction).sum(-1) - norm * (mass + .5 * curvature * norm)


def moments(y, w, cutoff=0.):
    # y is a residual distribution after subtracting the current reference.
    # (batch, atoms, space), (batch, laws, atoms). Truncated atoms are
    # protected by the reverse triangle inequality. Remaining atoms have
    # the exact unsmoothed value and tangent at the reference.
    r = y.norm(dim=-1)
    ok = r > cutoff
    inv = ok / r.masked_fill(~ok, 1.)
    g = w @ (y * inv[..., None])
    curvature = (w * inv[:, None]).sum(-1)
    mass = (w * (~ok)[:, None]).sum(-1)
    return g, mass, curvature


def support(g, m, h, lam):
    d = (lam[..., None] * g).sum(1)
    z = (lam * m).sum(1, keepdim=True)
    c = (lam * h).sum(1, keepdim=True)
    length = d.norm(dim=-1, keepdim=True)
    height = (length - z).clamp_min(0.)
    # h=0 is possible only if the mixture consists entirely of
    # truncated alternatives. Such a law alone rules out a gain.
    unit = d / length.masked_fill(length == 0., 1.)
    amplitude = height / c.masked_fill(c == 0., 1.)
    return unit * amplitude, .5 * amplitude * height


def solve(g, m, h, steps=24, refine=12):
    """Feasible lower and dual upper bounds for the surrogate.

    Pairwise conditional-gradient steps shift probability between two
    candidate laws. The dual directional derivative is their difference
    in payoff. Never emit a move whose *computed* lower bound is negative.
    The returned gap is to this surrogate, not to population risk.
    """
    assert g.ndim == 3 and m.shape == h.shape == g.shape[:2] and len(g) > 0
    lam = torch.full_like(h, 1. / h.shape[1])
    best = torch.zeros_like(g[:, 0])
    lower = torch.zeros_like(h[:, :1])
    for i in range(steps + 1):
        x, upper = support(g, m, h, lam)
        v = values(g, m, h, x)
        current, j = v.min(1, keepdim=True)
        best = torch.where(current > lower, x, best)
        lower = torch.maximum(current, lower)
        if i == steps or h.shape[1] == 1:
            break
        k = v.masked_fill(lam <= 0., -torch.inf).argmax(1, keepdim=True)
        # The entire feasible interval, including removal of a law.
        inc = torch.zeros_like(lam).scatter_(1, j, 1.)
        inc = inc - torch.zeros_like(lam).scatter_(1, k, 1.)
        ceiling = lam.gather(1, k)
        lo = torch.zeros_like(ceiling)
        hi = ceiling
        def slope(t):
            xt, _ = support(g, m, h, lam + t * inc)
            return (values(g, m, h, xt) * inc).sum(1, keepdim=True)
        edge = slope(ceiling) <= 0.
        for _ in range(refine):
            mid = .5 * (lo + hi)
            rise = slope(mid) > 0.
            lo, hi = torch.where(rise, lo, mid), torch.where(rise, mid, hi)
        step = torch.where(edge, ceiling, .5 * (lo + hi))
        lam = (lam + step * inc).clamp_min(0.)
        lam = lam / lam.sum(1, keepdim=True)
    return best, lower, upper, lam


def actual(y, w, d):
    z = y.norm(dim=-1) - (y - d[:, None]).norm(dim=-1)
    return (w * z[:, None]).sum(-1)


def checks():
    torch.set_num_threads(1)
    torch.manual_seed(4001)
    gaps = []
    for n in (1, 2, 5, 10):
        for cut in (0., .12):
            y = torch.randn(80, 27, 16, dtype=torch.double)
            y += torch.randn(80, 1, 16, dtype=y.dtype) * .66
            y *= torch.randn(80, 27, 1, dtype=y.dtype).exp()
            y[::3, :5] = 0.
            y[::13] = 0.
            w = torch.randn(80, n, 27, dtype=y.dtype).softmax(-1)
            g, m, h = moments(y, w, cut)
            x, lo, hi, lam = solve(g, m, h, 36)
            torch.testing.assert_close(lam.sum(-1), torch.ones_like(lam[:, 0]))
            assert (lam >= 0.).all() and (lo >= 0.).all() and (lo <= hi + 1.e-10).all()
            torch.testing.assert_close(values(g, m, h, x).amin(1, True), lo)
            assert (actual(y, w, x) + 1.e-10 >= lo).all()
            for v in (x * 1.4, -x, x * .09, y[:, 0], y[:, -1]):
                a = values(g, m, h, v)
                assert (actual(y, w, v) + 1.e-9 >= a).all()
                assert (a.min(1, True).values <= hi + 1.e-9).all()
            gaps.append(float((hi - lo).max()))
    # Opposite forecasts and the limiting atom at the reference.
    y = torch.tensor([[[1., 0.], [-1., 0.], [0., 0.]]], dtype=torch.double)
    w = torch.eye(3, dtype=y.dtype)[None]
    for p in (w[:, :2], w[:, [0, 2]], w):
        x, lo, hi, _ = solve(*moments(y, p))
        assert torch.equal(x, torch.zeros_like(x)) and hi.max() < 1.e-12
    w = torch.tensor([[[.7, 0., .3], [.8, 0., .2]]], dtype=y.dtype)
    x, lo, hi, _ = solve(*moments(y, w))
    torch.testing.assert_close(x, torch.tensor([[.4/.7, 0.]], dtype=y.dtype))
    torch.testing.assert_close(lo, torch.tensor([[.08/.7]], dtype=y.dtype))
    torch.testing.assert_close(lo, hi)
    print("validated 640 mixtures and zero atoms, maximum surrogate gap", max(gaps))


if __name__ == "__main__":
    checks()
