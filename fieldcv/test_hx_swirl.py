"""Synthetic invariance checks for HX pressure continuation."""
import unittest
import numpy as np

from .hx_swirl import _transfer, gap, predict, rigid_rotation, speed_factor
from .hxldc_center import panel


def example():
    rng = np.random.default_rng(88211)
    angle = (np.arange(40)+.1)*(2.*np.pi/40)
    q = .5+np.linspace(.31, .46, len(angle))[:, None]*np.column_stack((np.cos(angle), np.sin(angle)))
    xy = rng.uniform(-.44, .44, (800, 2))
    xy = xy[(xy[:, 0] < .20) | (xy[:, 0] > .30)]
    x = rng.uniform(size=(16, 5, 5))
    y = rng.normal(size=(16, 40, 4))
    s = dict(panel(x, q), y=y)
    z = panel(rng.uniform(size=(5, 5, 5)), .5+.5*xy)
    return s, z


class SwirlTest(unittest.TestCase):
    def test_query_gap_and_boundary_conditions(self):
        _, z = example()
        geo = gap(2.*z["q"][0]-1.)
        self.assertEqual(geo["axis"], 0)
        self.assertAlmostEqual(geo["left"], .20, delta=.01)
        self.assertAlmostEqual(geo["right"], .30, delta=.01)
        layer = speed_factor(np.array([[geo["left"], 0.], [geo["right"], .1], [-.4, 0.]]), geo)
        np.testing.assert_allclose(layer, [0., 0., 1.], atol=1.e-5)
        a = np.stack(np.meshgrid(np.arange(25), np.arange(25)), axis=2).reshape(-1, 2)
        with self.assertRaises(ValueError):
            gap(a)

    def test_rigid_positive_control(self):
        rng = np.random.default_rng(37)
        a = rng.normal(size=(100, 2))
        v = 1.2*np.column_stack((-a[:, 1], a[:, 0])) + [2., -1.]
        values = np.column_stack((np.zeros(len(v)), v, np.ones(len(v))))
        f, r2 = rigid_rotation(a, values)
        self.assertAlmostEqual(r2, 1.)
        np.testing.assert_allclose(f(a), .5*np.square(v).sum(1), atol=1.e-12)

    def test_single_circle_cannot_identify_quadratic_trend(self):
        # On a circle x²+y² is constant. This makes the extrapolation
        # matrix singular even if many probes are observed.
        s, z = example()
        angle = np.arange(40)*(2.*np.pi/40)
        q = .5+.37*np.column_stack((np.cos(angle), np.sin(angle)))
        with self.assertRaisesRegex(ValueError, "singular"):
            predict(dict(s, q=np.broadcast_to(q, s["q"].shape)), z)

    def test_transfer_respects_pressure_gauge_and_joint_scaling(self):
        s, z = example()
        a = 2.*s["q"][0]-1.
        b = 2.*z["q"][0]-1.
        geo = dict(gap(b), n_support=len(a))
        v = s["y"][:3, :, 1:]
        p = 10.-.5*np.square(v).sum(2)
        bg = np.zeros((3, len(b)))
        out, d = _transfer(a, b, v, p, bg, geo, "head")
        np.testing.assert_allclose(d["slope"], 1.)
        shifted, _ = _transfer(a, b, 3.*v, 9.*p-7., 9.*bg-7., geo, "head")
        np.testing.assert_allclose(shifted, 9.*out-7., atol=1.e-9)

    def test_no_target_leakage_and_batch_independence(self):
        s, z = example()
        with self.assertRaises(ValueError):
            predict(s, dict(z, y=np.ones(1)))
        with self.assertRaises(ValueError):
            predict(s, dict(z, sy=np.ones((len(z["x"]), 1, 1))))
        all_rows, diag = predict(s, z)
        one, _ = predict(s, {k: v[:1] for k, v in z.items()})
        self.assertEqual(all_rows.shape, (*z["q"].shape[:2], 4))
        self.assertGreaterEqual(min(diag["increment"]), 0.)
        np.testing.assert_allclose(all_rows[:1], one, atol=1.e-10)

    def test_permutation_and_pressure_only_control(self):
        s, z = example()
        rng = np.random.default_rng(5512)
        p = rng.permutation(z["q"].shape[1])
        direct, _ = predict(s, z)
        shuffled, _ = predict(s, dict(z, q=z["q"][:, p], w=z["w"][:, p]))
        np.testing.assert_allclose(direct[:, p], shuffled, atol=1.e-10)
        y = s["y"].copy()
        y[:, :, 1:] *= rng.uniform(.1, 10., size=y[:, :, 1:].shape)
        before, _ = predict(s, z, "mirror")
        after, _ = predict(dict(s, y=y), z, "mirror")
        np.testing.assert_allclose(before[:, :, 0], after[:, :, 0], atol=1.e-10)


if __name__ == "__main__":
    unittest.main()
