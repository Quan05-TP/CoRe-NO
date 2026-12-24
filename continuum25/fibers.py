"""Construct equivalent depth readouts and test short recurrences.

The equivalence test acts on actual PyTorch parameters of Response.
The recurrence diagnostics read development sources only. They use
hidden targets, so are never competitors in a blind evaluation.
"""
import copy
from pathlib import Path
import sys
import numpy as np


def roots(params, omega):
    a, b = params.reshape(4, 2, 8, 4)[..., :2].transpose(3, 0, 1, 2)
    phase = (omega[0]+1j*omega[1]).ravel() * np.exp(2j*np.arctan(.32*a))
    return 1.08/(1+np.exp(-2.35-.7*b))*phase


def frame(z):
    return z[..., None, :]**np.arange(5)[:, None]


def convert(model, other):
    """Both generators are constant in x and use the same band rotations."""
    import torch
    assert model.scheme == "Inward" and not torch.count_nonzero(model.params.weight)
    A, B = (frame(roots(p, model.omega.detach().numpy()))
            for p in (model.params.bias.detach().numpy(), other))
    t = np.linalg.pinv(B) @ A
    V = model.send.weight.detach().numpy()[80:].reshape(4, 2, 8, 2, -1)
    C = t @ (V[..., 0, :] + 1j*V[..., 1, :])
    w = np.stack([C.real, C.imag], -2).reshape(128, -1)
    with torch.no_grad():
        new = copy.deepcopy(model)
        new.params.bias.copy_(torch.from_numpy(other))
        new.send.weight[80:].copy_(torch.from_numpy(w))
    return new, A, B


def equivalent():
    import torch
    from . import response as r
    torch.set_num_threads(1)
    torch.manual_seed(12401)
    rng = np.random.default_rng(33257)
    for mode in r.P.I.MODES[:2]:
        m = r.Response("Inward", mode, torch.eye(84).repeat(2, 1, 1)).double().eval()
        # All four parameters, including the two couplers, are nonzero.
        m.params.bias.data.normal_(0., .23)
        m.params.weight.data.zero_()
        q = m.params.bias.detach().numpy().reshape(4, 2, 8, 4).copy()
        old = roots(q, m.omega.numpy())
        q[..., 0] += .685
        q[..., 1] -= .56
        fresh = roots(q, m.omega.numpy())
        assert np.min(np.abs(old[..., None]-fresh[..., None, :])) > 1.e-4
        u, A, B = convert(m, q.ravel())
        assert np.all(np.linalg.matrix_rank(A) == 5)
        assert np.all(np.linalg.matrix_rank(B) == 5)
        with torch.no_grad():
            x = .15*torch.randn(128, 75, dtype=torch.double)
            x[64:] += .5
            vals = [torch.cat(net(x), 1) for net in (m, u)]
            err = float((vals[0]-vals[1]).abs().max())
            torch.testing.assert_close(*vals, atol=2.e-10, rtol=1.e-10)
            W = torch.from_numpy(rng.standard_normal((17, 3, 75)))
            y = []
            for net in (m, u):
                f = torch.randn(17, 4, dtype=torch.double) if not y else f
                w = torch.randn(17, 4, 384, dtype=torch.double) if not y else w
                g = net.params.bias.expand(17, 4, -1).contiguous()
                y.append(net.apply_fixed(W, f, w, g))
            torch.testing.assert_close(*y, atol=1.e-10, rtol=1.e-10)
            d = np.linalg.norm(A-B)/np.linalg.norm(A)
            print(mode, "poles", round(d, 4), "cond", round(np.linalg.cond(B).max(), 3),
                  "full", "%.3g" % err, "action", "%.3g" % float((y[0]-y[1]).abs().max()))

def series(work, root):
    from .rays import archive
    from transfer24 import sets as S, crossing as G
    def view(a):
        return np.diff(a[..., -5:, 8:12, 5:15].astype(float), axis=-3)
    for k in ("Wave-Layer", "Wave-Gauss"):
        yield k, view(archive(work, k, 128))
    groups = []
    for i in S.index("cal","plate")[:14]:
        with np.load(root/"training/plate"/f"draw{i:05d}.npz", allow_pickle=False) as a:
            z = a["trajectory"][:, S.TIMES[:, None]+np.arange(-2, 3)]
            groups.append(view(z).reshape(-1, 4, 4, 10))
    yield "Plate", np.concatenate(groups)
    groups = []
    for i in range(80):
        with np.load(G.location(root, "screen", i), allow_pickle=False) as a:
            w = np.asarray(G.WINDOWS)[:, None]+np.arange(10, 15)
            groups.append(view(a["frame"][:, :, w]))
    v = np.concatenate(groups)
    yield "Pulse", v.reshape(-1, 4, 4, 10)
    yield "PulseSign", (.5*(v[:, 1::2]-v[:, ::2])).reshape(-1, 4, 4, 10)


def decompose(z):
    from .pathwise import rays, wave
    q = rays(z)
    a = np.cos((np.arange(4)[:, None]+.5)*np.arange(4)[None]*np.pi/4)
    a /= np.linalg.norm(a, axis=0)
    u = wave(q)@a
    assert np.isclose(np.linalg.norm(u), np.linalg.norm(wave(q)))
    return u


def forecast(x, order, end, mix=False, reg=.025):
    """One hidden example at a time. Fit depths <end. Extend with no refresh.

    Fit complex z_d = sum_j z_{d-j} c_j, pooled across *channels*
    within a single record in the diagonal scheme. Mix allows the
    transverse channels to condition each other. Walls share a map.
    """
    n, l, walls, bands = x.shape
    assert 1 <= order < end < l
    width = order*bands if mix else order
    def entry(arr, j):
        return np.concatenate([arr[j-t].reshape(n, walls, bands)
                               for t in range(1, order+1)], axis=-1).reshape(n, walls, order, bands)
    def pairs(arr, j):
        y = entry(arr, j).transpose(0, 1, 3, 2)
        return y.reshape(n, -1, width)
    buf = list(x[:, :end].swapaxes(0, 1))
    Z = np.concatenate([pairs(buf, j) for j in range(order, end)], 1)
    Y = x[:, order:end].reshape(n, Z.shape[1], -1)
    gram = Z.conj().transpose(0, 2, 1)@Z
    rhs = Z.conj().transpose(0, 2, 1)@Y
    scale = np.trace(gram, axis1=1, axis2=2).real[:, None, None]/width
    sol = np.linalg.solve(gram+reg*(scale+1.e-22)*np.eye(width), rhs)
    for j in range(end, l):
        buf.append((pairs(buf, j)@sol).reshape(n, walls, bands))
    return buf[-1]


def inspect(work, root):
    def energy(q):
        return np.vdot(q, q).real
    for name, z in series(work, root):
        x = decompose(z)
        assert x.shape == (len(z), 5, 2, 4)
        y = x[:, -1]
        h = [x[:, 2], x[:, 3]]
        for end in (3, 4):
            for order in (1, 2):
                for mix in (False, True):
                    h.append(forecast(x, order, end, mix))
        def values(buf):
            return [round(100*(1.-energy(y-q)/energy(y)), 3) for q in buf]
        print(name, len(x), round(100*energy(x[:, :, :, 0])/energy(x), 2),
              round(50*energy(x)/energy(z), 2), values(h))


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        equivalent()
    else:
        inspect(Path(sys.argv[1]), Path(sys.argv[2]))
