"""Synthetic checks of the support-fitted external response dictionary."""
import unittest
import numpy as np
from .response_prior import design


def fixture(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 14, 8))
    x[..., :2] = rng.random((n, 14, 2))
    return dict(x=x, xm=np.ones((n, 14), bool), q=rng.random((n, 7, 2)),
                w=np.full((n, 7), 1./7), sx=rng.random((n, 32, 2)),
                sy=rng.normal(size=(n, 32, 4)))


class ResponsePriorTests(unittest.TestCase):
    def setUp(self):
        self.s, self.z = fixture(9, 12), fixture(4, 15)

    def test_hidden_readings_labels_and_padding(self):
        for d in (self.s, self.z):
            d["xm"][:, 0] = False
            d["w"][:, -1] = 0.
        a, b = design(self.s, self.z, 16)
        for d, result in zip((self.s, self.z), (a, b)):
            self.assertEqual(result.shape, (len(d["q"]), 7, 65))
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_array_equal(result[:, :-1, 0], 1.)
            np.testing.assert_array_equal(result[:, -1], 0.)
            d["y"] = object()
            d["x"][:, 0] = np.nan
            d["q"][:, -1] = np.nan
            d["sx"][:, 1::2] = np.nan
            d["sy"][:, 1::2] = np.nan
        aa, bb = design(self.s, self.z, 16)
        np.testing.assert_allclose(a, aa)
        np.testing.assert_allclose(b, bb)
        self.s["sy"][:] = np.nan
        self.z["sy"][:] = np.nan
        az, bz = design(self.s, self.z, 0)
        np.testing.assert_array_equal(az[..., 57:], 0.)
        np.testing.assert_array_equal(bz[..., 57:], 0.)
        with self.assertRaises(ValueError):
            design(self.s, self.z, 16)

    def test_query_object_and_tile_invariance(self):
        a, b = design(self.s, self.z, 16)
        self.z["sy"][1:] *= 20
        self.z["x"][1:] = .5
        self.z["q"] = self.z["q"][:, 2:4]
        self.z["w"] = self.z["w"][:, 2:4]
        aa, bb = design(self.s, self.z, 16)
        np.testing.assert_allclose(a, aa)
        np.testing.assert_allclose(b[0, 2:4], bb[0])

    def test_constant_drivers_keep_spatial_basis(self):
        for d in (self.s, self.z):
            d["x"][..., 2:] = 1000.
        for result in design(self.s, self.z, 0):
            self.assertTrue(np.isfinite(result).all())
            self.assertGreater(result[..., 1:10].std(), 0.)
            np.testing.assert_allclose(result[..., 15:], 0.)

    def test_condition_assignment_matters(self):
        for d in (self.s, self.z):
            d["x"][..., 2] = np.arange(14) % 2
        s, z = design(self.s, self.z, 0)
        # Changing the indicator sign reverses its interaction with a fixed
        # nonindicator amplitude but leaves the ordinary layer unchanged.
        self.z["x"][..., 2] = 1.-self.z["x"][..., 2]
        _, swapped = design(self.s, self.z, 0)
        np.testing.assert_allclose(z[..., 22], swapped[..., 22])
        np.testing.assert_allclose(z[..., 34], -swapped[..., 34])
        self.assertGreater(np.linalg.norm(s[..., 34]), 0.)

    def test_dependent_depth_response(self):
        for d in (self.s, self.z):
            d["x"][..., 0] = np.linspace(0, 1, 14)
            d["x"][..., 1] = .5
            d["q"][..., 1] = np.linspace(0, 1, 7)
        _, z = design(self.s, self.z, 0)
        self.assertGreater(np.linalg.norm(z[:, 0, 21:45]-z[:, -1, 21:45]), 0.)
        self.z["x"] = self.z["x"][:, ::-1]
        _, rev = design(self.s, self.z, 0)
        np.testing.assert_allclose(z, rev, atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
