"""Signed exterior coordinates with the four available reflections.

Only the 72-scalar symmetric subset is used for the retrieval rule.
Translation by a constant baseline, sign, and scale are quotiented
out. No claim of physical symmetry of the target law is implied.
"""
import torch
from frontier36.risk import geometry


def perms(device):
    fx = torch.arange(4*2*2*4, device=device).reshape(4, 2, 2, 4)
    px = torch.arange(64, 72, device=device).reshape(2, 2, 2)
    tx = torch.arange(16, device=device).reshape(4, 4)
    xx, yy = [], []
    for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
        fi = ([3] if a else []) + ([1] if b else [])
        pi = ([1] if a else []) + ([2] if b else [])
        ti = ([0] if a else []) + ([1] if b else [])
        xx.append(torch.cat((fx.flip(fi).ravel(), px.flip(pi).ravel())))
        yy.append(tx.flip(ti).ravel())
    return torch.stack(xx), torch.stack(yy)


def norm(z):
    return z.flatten(1).square().mean(1, True).sqrt()


def orient(z):
    z = z.flatten(1)
    return z / z.norm(dim=-1, keepdim=True).clamp_min(1.e-15)


def split(x):
    g = geometry(x.device)
    x = x.double().index_select(1, torch.cat(g[:2]))
    x = x - x[:, :1]
    x = x - x.mean(1, True)
    v = x[:, :64].reshape(-1, 4, 16)
    u = x[:, 64:].reshape(-1, 2, 4)
    d = norm(torch.cat((v.diff(dim=1).flatten(1), u.diff(dim=1).flatten(1)), -1))
    return (x / d.clamp_min(1.e-23)).float(), d


def views(x):
    v = x[:, :64].reshape(-1, 4, 2, 2, 4)
    z = x[:, 64:].reshape(-1, 2, 2, 2)
    dv = v.diff(dim=1)
    dz = z.diff(dim=1)
    motion = torch.cat([dv.flatten(1), dz.flatten(1)], 1)
    grad = v.diff(dim=3)
    slope = v.diff(dim=4)
    spatial = torch.cat([grad.flatten(1), slope.flatten(1)], 1)
    bend = dv.diff(dim=1)
    front = dv[:, :, :, 0]
    back = dv[:, :, :, 1]
    def energy(q):
        return norm(q).clamp_min(1.e-8).log().clamp(-9., 7.)
    def match(a, b):
        return (orient(a) * orient(b)).sum(1, True)
    even = torch.cat([energy(q) for q in (x, spatial, bend, front, back, dz,
                                          dv.diff(dim=4), dv.diff(dim=3),
                                          dv[:, -1], dv.mean((2, 3, 4)))]+[
        match(dv[:, :-1], dv[:, 1:]), match(front[:, 1:], back[:, :-1]),
        match(back[:, 1:], front[:, :-1]), match(dv[:, :, 0], dv[:, :, 1])], 1)
    # The same norm for all reflected copies is required for a metric on orbits.
    def cat(a, b, c, r, s, t):
        return torch.cat((r ** .5 * orient(a), s ** .5 * orient(b), t ** .5 * orient(c)), 1)
    return (cat(motion, x, spatial, .55, .30, .15),
            cat(motion, dv.diff(dim=3), bend, .72, .13, .15),
            cat(motion, dv[:, -1], dz, .40, .46, .14)), even
