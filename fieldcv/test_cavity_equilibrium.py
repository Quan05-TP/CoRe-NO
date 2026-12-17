"""Data-free checks for the square-cavity prior and equal-information controls."""
import unittest
import numpy as np

from . import cavity_equilibrium as model
from .hxldc_center import panel, reference


def fixture():
    rng = np.random.default_rng(88)
    width, n = 20, 21
    q = rng.uniform(.05, .95, (width, 2))
    q[::2, 0] = rng.choice([.24, .76], width//2)
    q[1::2, 1] = rng.choice([.25, .75], width//2)
    x = np.zeros((n, 50, 3))
    x[:, :, 0] = np.linspace(0., 1., 50)
    x[:, :, 2] = rng.uniform(.5, 3., (n, 50))
    psi, grad = model.square_modes(4.*(q-.5))
    u = np.linalg.norm(grad, axis=1)
    values = np.column_stack((-20.+4.*psi-u*u, 1.+psi, u))
    labels = values[None]*x[:16, -1, 2, None, None]**[2., 2., 1.]
    return dict(panel(x[:16], q), y=labels), panel(x[16:], rng.uniform(.3, .7, (16, 2)))


class EquilibriumTest(unittest.TestCase):
    def test_square_vorticity_and_rotations(self):
        x = np.random.default_rng(77).uniform(-1., 1., (13, 2))
        p, g = model.square_modes(x)
        trace = np.zeros(len(g))
        for i, step in enumerate(1.e-5*np.eye(2)):
            a, b = model.square_modes(x+step)
            c, d = model.square_modes(x-step)
            np.testing.assert_allclose((a-c)/2.e-5, g[:, i], atol=1.e-8)
            trace += (b[:, i]-d[:, i])/2.e-5
        np.testing.assert_allclose(trace, 2., atol=1.e-8)
        rot = np.array([[0., -1.], [1., 0.]])
        r, v = model.square_modes(x@rot)
        np.testing.assert_allclose(r, p)
        np.testing.assert_allclose(v, g@rot)

    def test_unshifted_solution_and_pressure_gauge(self):
        s, z = fixture()
        q, t = s["q"][0], z["q"][0]
        psi, grad = model.square_modes(4.*(t-.5))
        u = np.linalg.norm(grad, axis=1)
        f = s["y"][:3]
        y, loc = model.equilibrium(q, t, f)
        amp = s["x"][:3, -1, 2, None]
        np.testing.assert_allclose(loc, 0., atol=1.e-12)
        np.testing.assert_allclose(y[..., 0], (-20.+4.*psi-u*u)*amp**2, atol=1.e-10)
        np.testing.assert_allclose(y[..., 2], u*amp, atol=1.e-10)
        # Gauge equivariance of the spatial step alone. Signed-root driver
        # regression depends on the convention used for training pressure.
        h, _ = model.equilibrium(q, t, f+[13., 0., 0.])
        np.testing.assert_allclose(h, y+[13., 0., 0.], atol=1.e-10)

    def test_hidden_channels_and_object_locality(self):
        s, z = fixture()
        with self.assertRaises(ValueError):
            model.predict(s, dict(z, y=s["y"]))
        with self.assertRaises(ValueError):
            model.predict(s, dict(z, sy=np.ones((5, 1, 1))))
        for layout in model.LAYOUTS:
            ref = reference(s, 11213, layout)
            f = model.predict(ref, z)
            self.assertTrue(np.isfinite(f).all())
            h = model.predict(ref, {k: v[:1] for k, v in z.items()})
            np.testing.assert_allclose(f[:1], h, atol=1.e-8)
            if layout != "complement":
                np.testing.assert_array_equal(f, model.evaluate(ref, z, "lifted_ridge")[0])

    def test_raw_dual_matches_primal_per_site(self):
        s, z = fixture()
        X, Z = model.drivers(s, z)
        q, predicted = model.site_fields(s, z, share=False, transformed=False)
        order = np.lexsort((s["q"][0, :, 1], s["q"][0, :, 0]))
        np.testing.assert_array_equal(s["q"][0, order], q)
        for i, penalty in enumerate((.001, .0001, .0001)):
            coef = np.linalg.solve(X.T@X+penalty*np.eye(X.shape[1]), X.T@s["y"][:, order, i])
            np.testing.assert_allclose(predicted[..., i], Z@coef, atol=1.e-7)


if __name__ == "__main__":
    unittest.main()
