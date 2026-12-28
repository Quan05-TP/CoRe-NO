"""Paired virtual sensors on continuous source fields.

The same field is drawn once for all actions. Sensor noise is drawn once per
available site/time *before* the action. No query-dependent renormalization of
the noise or hidden labels. Only source-domain labels are constructed here.
"""
import math
import torch
from .geometry import CORE, PAIRS, ACTIVE, DEV, PRIMARY, CROSS, UNSEEN, LONG

# Reading IDs are converted to physical sampling coordinates before fitting.
CATALOG = tuple((l, 0) for l in DEV + UNSEEN) + tuple(
    (l, a) for l in ACTIVE for a in range(1, len(PAIRS)))
INDEX = {p: i for i, p in enumerate(CATALOG)}
EXAMPLES = 4096
SEEDS = (531113, 531119, 531133, 531143, 531151, 531157, 531169, 531173)
assert len(INDEX) == len(CATALOG)


def grid(layout, device):
    p = [(x + .5, y + .5, t) for t in layout.times() for x, y in layout.sites()]
    p += [(x + .5, y + .5, t) for t in (-1, 0, 1, 2) for x, y in CORE]
    return torch.tensor(p, dtype=torch.float32, device=device).T.contiguous()


def draw(layout, n, kind, seed, device="cpu", noise=True):
    """Wave packets, scattering, nonlinear advected fields, fronts, rolls.

    The latent coordinates have no benchmark-specific units. Scale factors
    linking archived native clocks to physical time are independent of kind.
    """
    gen = torch.Generator(device=device).manual_seed(seed)

    def un(lo=0., hi=1., m=1):
        return torch.rand(n, m, generator=gen, device=device) * (hi - lo) + lo

    def norm(m=1):
        return torch.randn(n, m, generator=gen, device=device)

    def log(lo, hi):
        return un(math.log(lo), math.log(hi)).exp()

    def angle():
        return un(-math.pi, math.pi)

    xx, yy, tt = grid(layout, device)
    x, y, t = xx[None], yy[None], tt[None]
    axis = angle()
    q = x * axis.cos() + y * axis.sin()
    r = -x * axis.sin() + y * axis.cos()
    k = log(.035, 2.8)
    speed = log(.08, 5.)
    rate = log(.07, 2.9)
    width = log(.035, 2.4)
    field = 0.
    if kind in (0, 1, 2, 3, 4):
        # Approximately isotropic, a single cone, or two crossing cones.
        tail = log(.15, 2.8)
        inc = un(.07, 1.)
        bias = angle()
        phase = un(-4., 4.)
        for j in range(24):
            th = angle() if kind == 0 else width * norm() + (bias if kind == 2 and j % 2 else 0.)
            d = q * th.cos() + r * th.sin()
            a = 1. - inc * un().pow(tail)
            if kind == 4:
                d = d + log(.0001, .03) * norm() * (q * q + r * r)
            u = k * (a.sqrt() if kind == 3 else a) * d - rate * a * t
            field = field + norm() * (u + angle()).sin()
        field = .285 * field
        if kind in (1, 3):
            x0 = k * q - rate * t * (2. if kind == 3 else 1.) + phase
            field = field * (un(.05, 1.) + torch.exp(-.5 * (x0 * log(.04, .8)).square()))
        field = field * torch.exp(-log(.0003, .07) * t)
    elif kind in (5, 6):
        # Unknown centers of curvature and correlated specular arrivals.
        for j in range(6):
            th = angle()
            d = q * th.cos() + r * th.sin()
            rad = log(3., 120.)
            z = (rad.square() - 2 * rad * d + q.square() + r.square()).clamp_min(.09).sqrt()
            phase = (z - rad + un(-9., 9.)) * k - rate * t
            envelope = torch.exp(-.5 * (phase * log(.08, .65)).square())
            pulse = torch.sinc(phase / math.pi) if kind == 5 else (phase + angle()).cos()
            field = field + norm() * pulse * envelope * (rad / z).sqrt() / (j + 1) ** .5
    elif kind in (7, 8, 9, 10, 11, 12):
        # Plumes, stirring, persistent and rapidly renewing eddies.
        k = log(.024, .84)
        shear = un(-.055, .055)
        curved = un(-.018, .018)
        a = log(.42, 2.3)
        vx = speed * (1. + r * shear)
        z = k * (q - vx * t + curved * r * r)
        static = 0.
        vary = log(.003, .4)
        for j in range(18):
            th = angle()
            w = log(.42, 2.55)
            pos = (z * th.cos() + a * k * r * th.sin()) * w + angle()
            if kind in (9, 11):
                pos = pos + vary * norm(11).index_select(1, (tt + 8).long())
            else:
                pos = pos + vary * t * norm()
            field = field + norm() * pos.sin()
            static = static + norm() * ((th.cos() * q + th.sin() * r) * k * w + angle()).cos()
        field = field / 3.
        if kind in (8, 9, 10, 11):
            front = (field + norm() * .7) * log(.75, 6.5)
            field = front.tanh() if kind in (8, 9) else torch.exp(-front.square())
        field = field + static * log(.0003, .35) + norm() * r * log(.0001, .13)
    elif kind in (13, 14):
        # Correlated long-range roll harmonics. A random linear drift can
        # dominate levels without providing useful information on increments.
        k = log(.03, .44)
        aspect = log(.46, 2.2)
        rate = log(.007, .51)
        phase = angle()
        for j in range(1, 10):
            base = k * (q + un(-.32, .32) * r) * j ** .65
            u = base + phase - rate * t * norm() + angle()
            v = k * r * aspect * un(.4, 2.4) + angle() + rate * t * norm()
            field = field + norm() * u.sin() * v.cos() / j ** .92
        if kind == 14:
            field = (field * log(.47, 3.6)).tanh()
        field = field + r * log(.006, .38) + un(-3., 3.)
    elif kind == 15:
        # Finite-width compact signals. Different families can produce
        # identical common histories and different additional readings.
        for _ in range(4):
            th = angle()
            d = q * th.cos() + r * th.sin()
            u = (d - speed * t - un(-4., 4.)) / log(.6, 4.5)
            field = field + norm() * torch.where(
                u.abs() < 1., (u * (math.pi / 2.)).cos().pow(4), 0.)
    else:
        raise ValueError(kind)
    obs = field[:, :-64].reshape(n, layout.frames, 33)
    if noise:
        amp = obs[:, :, :23].flatten(1).std(1, keepdim=True) * log(.00001, .051)
        obs = obs + amp[:, None] * norm(layout.frames * 33).reshape_as(obs)
    diff = torch.diff(field[:, -64:].reshape(n, 4, 16), dim=1)
    dt = log(.018, 1.8)
    return obs, diff, dt


def pack(layout, obs, dy, dt, actions=None):
    n = len(obs)
    if actions is None:
        hist = obs[:, :, list(layout.ids())]
        code = torch.full_like(dt, INDEX[layout, 0])
    else:
        assert layout in ACTIVE
        which = torch.as_tensor(PAIRS, device=obs.device)[actions] + 23
        last = obs.gather(2, which[:, None].expand(n, 3, 2))
        hist = torch.cat([obs[:, :, :23], last], dim=2)
        code = torch.tensor([INDEX[layout, j] for j in range(len(PAIRS))],
                            device=obs.device)[actions, None].float()
    return torch.cat((hist.reshape(n, 75), code, dt, dy.flatten(1)), dim=1)


@torch.no_grad()
def bank(slot, parts=64, n=EXAMPLES, device="cuda", stage=0, sampler=draw):
    """Disjoint shards. Same bank and minibatch indices for all readers."""
    import random
    assert 0 <= slot < 8 and stage in range(6)
    base = 530000000 + stage * 1000000 + 10000 * slot
    chooser = random.Random(base)
    g = torch.Generator(device=device).manual_seed(base)
    rows = []
    schedule = list(range(16))
    for i in range(parts):
        if i % 16 == 0:
            chooser.shuffle(schedule)
        k = schedule[i % 16]
        if i % 8 < 3:
            layout = PRIMARY[(i // 8 * 3 + slot * 5 + i % 8) % len(PRIMARY)]
        elif i % 8 == 3:
            layout = chooser.choice(LONG)
        elif i % 8 in (4, 5):
            layout = chooser.choice(DEV)
        else:
            layout = ACTIVE[(i // 8 * 2 + slot + i % 8) % len(ACTIVE)]
        o, y, d = sampler(layout, n, k, base + i + 1, device)
        a = torch.randint(len(PAIRS), (n,), generator=g, device=device) if i % 8 in (6, 7) else None
        rows.append(pack(layout, o, y, d, a))
    out = torch.cat(rows)
    if out.shape != (n * parts, 125) or not torch.isfinite(out).all():
        raise ValueError("invalid source shard")
    return out
