"""Regression checks for exterior-only retrieval and RMS minorants."""
import torch
from . import orbit as O, symmetry as S
from frontier36.risk import geometry


def test_orbit():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(402701)
    generate = lambda *s: torch.randn(*s, generator=generator, dtype=torch.float64)
    a, b = generate(95,75), generate(95,16)
    q = generate(4,75)
    lib = O.Library.build(a,b)
    ix = torch.cat(geometry(q.device)[:2])
    mask = torch.ones(75, dtype=torch.bool)
    mask[ix] = False
    assert ix.unique().numel() == 72
    altered = q.clone()
    altered[:,mask] = 1.e6
    u, d = S.split(q)
    px, py = S.perms(q.device)
    x = [q, altered, -3.*q+70.]
    for arr in px:
        assert arr.unique().numel() == 72
        z = q.clone()
        z[:,ix] = q[:,ix[arr]]
        x.append(z)
        v, s = S.split(z)
        torch.testing.assert_close(d, s)
        torch.testing.assert_close(u[:,arr], v)
        torch.testing.assert_close(S.views(u)[1], S.views(v)[1])
    x.append(torch.ones_like(q))
    pred, report = O.run(lib,torch.cat(x),batch=4,big=16,k=24)
    for field in pred.values():
        base, other, scale, *tail = field.split(len(q))
        torch.testing.assert_close(base,other)
        torch.testing.assert_close(-3.*base,scale,rtol=2.e-5,atol=2.e-5)
        assert torch.count_nonzero(tail.pop()) == 0
        for values, perm in zip(tail,py):
            torch.testing.assert_close(base[:,perm],values,rtol=2.e-4,atol=2.e-4)
    for name in ("Hold","Mean","Ridge","Median"):
        low, ref, gap = [report[f+name] for f in ("lower","empirical","gap")]
        assert torch.all((low>=0.) & (ref+1.e-10>=low) & (gap>=-1.e-10))


if __name__ == "__main__":
    test_orbit()
    print("OK exterior subset, affine scaling, orientation, constant query and common lower bounds")
