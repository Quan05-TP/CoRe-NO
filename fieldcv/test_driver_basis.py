"""Synthetic signal, masking and leakage checks for the shared dictionary."""
import unittest
import numpy as np

from .driver_basis import basis


def _example(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 16, 8))
    x[..., :2] = rng.uniform(size=(n, 16, 2))
    return dict(x=x, xm=np.ones(x.shape[:2], bool),
                q=rng.uniform(size=(n, 8, 2)), w=np.ones((n, 8))/8.,
                sx=rng.uniform(size=(n, 32, 2)), sy=rng.normal(size=(n, 32, 3)))


class DriverBasisChecks(unittest.TestCase):
    def setUp(self):
        self.a = _example(10, 10)
        self.b = _example(4, 20)

    def test_masking_and_shape(self):
        for d in (self.a, self.b):
            d["xm"][:, -1] = False
            d["w"][:, 0] = 0.
        a, b = basis(self.a, self.b, 16)
        for d, result in zip((self.a, self.b), (a, b)):
            self.assertEqual(result.shape, (len(d["w"]), 8, 40))
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_array_equal(result[:, 0], 0.)
            np.testing.assert_array_equal(result[:, 1:, 0], 1.)
            d["x"][:, -1] = np.nan
            d["q"][:, 0] = np.nan
            d["sx"][:, 1::2] = np.nan
            d["sy"][:, 1::2] = np.nan
            d["y"] = object()
        aa, bb = basis(self.a, self.b, 16)
        np.testing.assert_allclose(a, aa)
        np.testing.assert_allclose(b, bb)

    def test_query_independence(self):
        a, b = basis(self.a, self.b, 16)
        for key in ("x", "q", "sy", "sx"):
            self.b[key][1:] *= .1
        aa, bb = basis(self.a, self.b, 16)
        np.testing.assert_allclose(a, aa)
        np.testing.assert_allclose(b[0], bb[0])
        one = {k:v[:1] for k,v in self.b.items()}
        replay = basis(self.a, one, 16)[1]
        np.testing.assert_allclose(b[0], replay[0])
        # Reordering query locations only permutes the output.
        self.b["q"] = self.b["q"][:, ::-1]
        rev = basis(self.a, self.b, 16)[1]
        np.testing.assert_allclose(bb[:, ::-1], rev)

    def test_k0_does_not_consume_sensors(self):
        for d in (self.a, self.b):
            d["sy"][:] = np.nan
            d["sx"][:] = np.nan
        for v in basis(self.a, self.b, 0):
            np.testing.assert_array_equal(v[..., 36:], 0.)
        with self.assertRaises(ValueError):
            basis(self.a, self.b, 16)
        with self.assertRaises(ValueError):
            basis(self.a, self.b, 3)

    def test_interior_sequence_vs_domain_face(self):
        for d in (self.a, self.b):
            d["x"][..., 0] = np.linspace(0, 1, d["x"].shape[1])
            d["x"][..., 1] = .5
        a, _ = basis(self.a, self.b, 0)
        np.testing.assert_array_equal(a[..., 8:10], 0.)
        np.testing.assert_array_equal(a[..., 24:36], 0.)
        self.assertGreater(np.linalg.norm(a[..., 10:24]), 0.)
        for d in (self.a, self.b):
            d["x"][..., 1] = 0.
        a, _ = basis(self.a, self.b, 0)
        self.assertGreater(np.linalg.norm(a[..., 24:30]), 0.)
        self.assertGreater(np.linalg.norm(a[..., 30:36]), 0.)

    def test_constant_inputs_and_one_reference(self):
        for d in (self.a, self.b):
            d["x"][..., 2:] = 8.
            d["sy"][:] = 3.
        one = {k:v[:1] for k,v in self.a.items()}
        for result in basis(one, self.b, 16):
            self.assertTrue(np.isfinite(result).all())
            np.testing.assert_array_equal(result[..., 10:], 0.)


if __name__ == "__main__":
    unittest.main()
