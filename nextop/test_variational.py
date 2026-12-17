"""CPU-only manufactured tests and optional cost simulation.

Run python -B -m unittest nextop.test_variational for numerical checks.
Run python -B -m nextop.test_variational --bench for a synthetic 512-by-64
training fit and separate 256-by-256 prediction for each field type.
"""
import os
if __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

from time import perf_counter
import unittest
import numpy as np
import torch

from . import variational as v


def geometry(c, n):
    if c == 1:
        # Uniform samples including the corners of the square.
        t = np.arange(n//4)/(n//4)
        side = np.column_stack((t, np.zeros_like(t)))
        xy = np.vstack((side, np.column_stack((np.ones_like(t), t)), 1.-side,
                        np.column_stack((np.zeros_like(t), 1.-t))))
        normal = np.repeat([[0., -1.], [1., 0.], [0., 1.], [-1., 0.]], n//4, axis=0)
        return xy, normal
    loops = [(.5, .5, .5, n//2)]
    for x, y in ((.3, .3), (.7, .3), (.3, .7), (.7, .7)):
        loops.append((x, y, .105, n//8))
    xy, normal = [], []
    for i, (x, y, r, k) in enumerate(loops):
        theta = 2.*np.pi*np.arange(k)/k
        unit = np.column_stack((np.cos(theta), np.sin(theta)))
        xy.append(unit*r + [x, y])
        normal.append(-unit if i else unit)
    return np.vstack(xy), np.vstack(normal)


def manufactured(c, b=12, n=128, points=48, seed=814, random_load=False):
    """Affine harmonic or constant-stress solution in physical coordinates 2q."""
    xy, normal = geometry(c, n)
    rng = np.random.default_rng(seed)
    q = rng.uniform(.05, .95, (b, points, 2))
    if c == 2:
        for _ in range(30):
            bad = np.linalg.norm(q-.5, axis=2) >= .49
            for x in (.3, .7):
                for y in (.3, .7):
                    bad |= np.linalg.norm(q-[x, y], axis=2) < .11
            if not bad.any():
                break
            q[bad] = rng.uniform(.05, .95, (int(bad.sum()), 2))
    grad = rng.normal(size=(b, c, 2))
    intercept = rng.normal(size=(b, 1, c))
    field = (2.*q)@grad.transpose(0, 2, 1)+intercept
    at_boundary = (2.*xy)@grad.transpose(0, 2, 1)+intercept
    if c == 1:
        flux = grad
    else:
        div = np.trace(grad, axis1=1, axis2=2)
        flux = grad+grad.transpose(0, 2, 1)+2.*div[:, None, None]*np.eye(2)
    traction = normal@flux.transpose(0, 2, 1)
    x = np.zeros((b, n, 8), np.float32)
    x[..., :2] = xy
    if c == 1:
        hard = ((xy[:, 0] == 0.) | (xy[:, 1] == 0.))[None, :, None]
        alpha = np.where(hard, 1., np.where(xy[:, 1:2] == 1., .5, 0.))
    else:
        hard = (np.arange(n) >= n//2)[None, :, None]
        alpha = hard.astype(float)
    if random_load:
        if c == 1:
            hard = rng.random((b, n, 1)) < .25
            alpha = np.where(hard, 1., rng.random((b, n, 1)))
        at_boundary = np.zeros_like(at_boundary)
        traction = rng.normal(size=traction.shape)
    for j in range(c):
        x[..., 2+3*j] = alpha[..., 0]
        x[..., 3+3*j] = ~hard[..., 0]
        x[..., 4+3*j] = (alpha*at_boundary + np.where(hard, 0., traction))[..., j]
    y = np.zeros((b, points, 4), np.float32)
    y[..., :c] = (field - np.arange(c) - .5)/2.
    return dict(x=torch.from_numpy(x), q=torch.tensor(q, dtype=torch.float32),
                y=torch.from_numpy(y), xm=torch.ones(b, n, dtype=torch.bool),
                sy=torch.empty(b, 0, 32), sx=torch.empty(b, 0, 2),
                cm=(torch.arange(4) < c).expand(b, -1), w=torch.full((b, points), 1./points))


def visible(batch):
    return {k: t for k, t in batch.items() if k != "y"}


def bench():
    """Stress execution only. Random loads decouple labels from inputs."""
    torch.set_num_threads(1)
    for c in (1, 2):
        d = manufactured(c, b=512, n=256, points=64, random_load=True)
        z = visible(manufactured(c, b=256, n=256, points=256, seed=21, random_load=True))
        start = perf_counter()
        model = v.Variational(d)
        built = perf_counter()
        result = model(z)
        end = perf_counter()
        print(dict(channels=c, holes=int(model.holes), setup_s=round(built-start, 4),
                   inference_s=round(end-built, 4), shape=tuple(result.shape),
                   finite=bool(result.isfinite().all())), flush=True)
        dense = {k: t[:1] for k, t in z.items()}
        dense.update(q=z["q"].reshape(1, 256**2, 2),
                     w=z["w"].reshape(1, 256**2)/256.)
        start = perf_counter()
        value = model(dense)
        print(dict(single_object_s=round(perf_counter()-start, 4),
                   shape=tuple(value.shape), finite=bool(value.isfinite().all())), flush=True)


class TestVariational(unittest.TestCase):
    def test_farthest_point_perforated_disk(self):
        # Synthetic sampling counts mimic a dense outer trace and many
        # small inner contours. No hidden mesh or domain mask is supplied.
        from .data import _indices
        def circle(k):
            angle = 2.*np.pi*np.arange(k)/k
            return np.column_stack((np.cos(angle), np.sin(angle)))
        rings = [.5*circle(748)+.5]
        rings.extend(.5+.29*center+.05*circle(80) for center in circle(7))
        raw = np.vstack(rings).astype("f4")
        xy = raw[_indices(raw)].astype(float)
        self.assertEqual(len(xy), 256)
        nodes, cells, length, holes = v._mesh(xy)
        self.assertEqual(holes, 7)
        self.assertTrue((length > 0.).all())
        for center in .5+.29*circle(7):
            distance = np.linalg.norm(nodes[cells].mean(1)-center, axis=1)
            self.assertGreater(distance.min(), .044)

    def test_mixed_affine_dirichlet_neumann_robin_and_elasticity(self):
        for c in (1, 2):
            with self.subTest(channels=c):
                d = manufactured(c)
                z = manufactured(c, seed=13)
                m = v.Variational(d)
                self.assertEqual(int(m.holes), 0 if c == 1 else 4)
                p = m(visible(z))
                self.assertEqual(p.shape, z["y"].shape)
                self.assertFalse(p[..., c:].any())
                rmse = (p[..., :c]-z["y"][..., :c]).square().mean().sqrt()
                self.assertLess(rmse.item(), .015 if c == 1 else .005)
                self.assertEqual(len(list(m.parameters())), 0)

    def test_condensation_preserves_rigid_modes(self):
        xy, _ = geometry(2, 128)
        nodes, cells, _, _ = v._mesh(xy)
        k = v._stiffness(nodes, cells, 2, .5)
        e, s = v._condense(k, len(xy)*2)
        np.testing.assert_allclose(s.T, s, atol=1.e-11)
        for u in (nodes*0.+[.25, -.75], nodes[:, ::-1]*[1., -1.]):
            trace = u[:len(xy)].ravel()
            np.testing.assert_allclose(k@u.ravel(), 0., atol=1.e-10)
            np.testing.assert_allclose(e@trace, u[len(xy):].ravel(), atol=1.e-10)
            np.testing.assert_allclose(s@trace, 0., atol=1.e-10)

    def test_mixed_boundary_solves_agree_with_dense_elimination(self):
        rng = np.random.default_rng(41)
        n = 19
        a = rng.normal(size=(n, n))
        k = a.T@a+np.eye(n)
        h = rng.uniform(.1, .5, n)
        bc = rng.uniform(.1, .8, (9, n, 3))
        bc[:, :, 1] = rng.integers(2, size=(9, n))
        bc[1, :, :2] = bc[0, :, :2]
        bc[-1, :, 1] = 0.
        bc[-2, :, :2] = [0., 1.]
        solution = v._trace(k, h, bc, 2.).sum(1)
        for case, got in zip(bc, solution):
            alpha, natural, g = case.T
            mass = np.where(natural, 2.*h, 1.)
            expected = np.linalg.solve(k*natural[:, None]+np.diag(alpha*mass), g*mass)
            np.testing.assert_allclose(got, expected, atol=1.e-10)

    def test_masked_values_query_chunks_permutations_and_state(self):
        d = manufactured(1)
        a = v.Variational(d)
        z = visible(manufactured(1, seed=931))
        pred = a(z)
        pad = torch.nn.functional.pad
        # Invalid values only in padding. The padded training labels and
        # candidate positions never contribute to the fitted calibration.
        padded = dict(d, y=pad(d["y"], (0, 0, 0, 3), value=float("nan")),
                      q=pad(d["q"], (0, 0, 0, 3), value=float("nan")),
                      w=pad(d["w"], (0, 3)))
        b = v.Variational(padded)
        torch.testing.assert_close(b(z), pred)
        changed = v.Variational(dict(d, y=d["y"]*.25))
        self.assertFalse(torch.allclose(changed(z), pred))
        changed.load_state_dict(a.state_dict(), strict=True)
        shuffled = dict(z, x=pad(z["x"].flip(1), (0, 0, 0, 5), value=float("nan")),
                        xm=pad(z["xm"], (0, 5)))
        torch.testing.assert_close(changed(shuffled), pred)
        torch.testing.assert_close(a(dict(z, q=z["q"][:, :7])), pred[:, :7])
        for forbidden in (dict(sy=torch.ones(1)), dict(y8=torch.ones(1)), dict(y=d["y"])):
            with self.assertRaises(ValueError):
                a(dict(z, **forbidden))

    def test_unknown_source_and_neumann_gauge(self):
        # h and its gradient vanish at the boundary. Adding +/- h to a
        # homogeneous solution changes the body source but no observations.
        d = manufactured(1, n=64)
        x = d["x"].clone()
        x[:, :, 2:5] = torch.tensor([0., 1., 0.])
        p = v.Variational(dict(d, x=x, y=d["y"]*0.))(dict(visible(d), x=x))
        self.assertTrue(p.isfinite().all())
        u, w = d["q"].unbind(2)
        h = (16*u*(1.-u)*w*(1.-w))**2
        plus = (p[:, :, 0]-h).square().mean()
        minus = (p[:, :, 0]+h).square().mean()
        self.assertGreaterEqual(max(plus, minus).item(), h.square().mean().item()-1.e-7)


if __name__ == "__main__":
    import sys
    if "--bench" in sys.argv:
        bench()
    else:
        unittest.main()
