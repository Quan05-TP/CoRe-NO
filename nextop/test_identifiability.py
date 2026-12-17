"""Controlled trial spaces with explicit hidden responses and noise."""
import unittest
import numpy as np

from .identifiability import demo, fit


class CertificateTest(unittest.TestCase):
    def test_missing_interaction_even_with_full_marginal_ranks(self):
        cases = {r["scenario"]: r for r in demo()}
        self.assertEqual(cases["unpaired_modes"]["rank"], 3)
        self.assertEqual(cases["unpaired_modes"]["half_gap"], 1.)
        self.assertEqual(cases["missing_region"]["half_gap"], 1.)
        self.assertEqual(cases["complete"]["half_gap"], 0.)
        self.assertAlmostEqual(cases["weak_measurement"]["gain"], 1000.)
        self.assertAlmostEqual(cases["weak_measurement"]["bound"], 1.)
        self.assertAlmostEqual(cases["complete"]["bound"], .001)

    def test_same_inputs_different_fields_and_one_extra_sensor(self):
        # Piecewise-linear feature is zero on the lower half. All drivers
        # appear below the gap. Only driver e1 has an observation above it.
        g = np.eye(2)[[0, 1, 0]]
        phi = np.array([[1., 0.], [1., 0.], [1., 1.]])
        labels = np.array([.2, -.3, .6])
        h = np.eye(2)[[1, 1]]
        q = np.array([[1., .5], [1., 1.]])
        w = np.array([2., 3.])
        cert = fit(g, phi, labels, chunk=1)
        result = cert.witness(h, q, weights=w)
        preds = []
        for key in ("minus", "plus"):
            c = result[key]
            np.testing.assert_allclose(((g @ c)*phi).sum(1), labels, atol=1.e-12)
            self.assertAlmostEqual(np.linalg.norm(c), 1.)
            preds.append(((h @ c)*q).sum(1))
        gap = np.sqrt(np.average((preds[0]-preds[1])**2, weights=w))/2.
        self.assertAlmostEqual(gap, result["half_gap"])
        self.assertAlmostEqual(gap, np.sqrt((1.-.29)*.7))
        full = fit(np.vstack((g, h[-1])), np.vstack((phi, q[-1])),
                   np.r_[labels, preds[0][-1]])
        self.assertEqual(full.witness(h, q)["half_gap"], 0.)
        np.testing.assert_allclose(full.evaluate(h, q)["prediction"], preds[0])

    def test_chunked_vs_dense_masked_noise_bounds(self):
        rng = np.random.default_rng(810)
        g, phi = rng.normal(size=(17, 4)), rng.normal(size=(17, 8, 3))
        w = rng.uniform(.1, 1., (17, 8))
        w[::2, 3] = 0.
        c = rng.normal(size=(4, 3))
        clean = np.einsum("nd,dk,nlk->nl", g, c, phi)
        noise = rng.normal(size=w.shape)*.05
        y = clean+noise
        valid = w > 0
        a = (g[:, None, :, None]*phi[:, :, None, :])[valid].reshape(-1, 12)
        root = np.sqrt(w[valid])
        pinv = np.linalg.pinv(a*root[:, None])
        phi[~valid] = y[~valid] = np.nan
        cert = fit(g, phi, y, w, chunk=9)
        np.testing.assert_allclose(cert.center, pinv @ (y[valid]*root), atol=1.e-12)
        self.assertGreater(cert.residual, 0.)
        query = np.nan_to_num(phi)
        values = cert.evaluate(g, query, radius=np.linalg.norm(c),
                               noise=np.linalg.norm(noise[valid]*root))
        np.testing.assert_allclose(values["gain"][valid], np.linalg.norm(a @ pinv, axis=1))
        self.assertTrue(np.all(abs(values["prediction"]-clean)[valid] <= values["bound"][valid]))
        with self.assertRaises(ValueError):
            cert.witness(g, query, radius=100.)

    def test_numerical_cutoff_is_not_an_exact_nullspace(self):
        g = np.ones((2, 1))
        phi = np.diag([1., 1.e-6])
        weak = fit(g, phi, rtol=1.e-4)
        self.assertEqual(weak.rank, 1)
        with self.assertRaises(ArithmeticError):
            weak.witness(g, np.eye(2), tolerance=1.e-9)
        exact = fit(g, phi)
        self.assertEqual(exact.nullity, 0)
        self.assertAlmostEqual(exact.condition, 1.e6)
        with self.assertRaises(ValueError):
            fit(g, phi, [1., 1.]).witness(g, phi, radius=1.)

    def test_zero_design_and_inconsistent_repeats(self):
        g = np.ones((2, 1))
        cert = fit(g, np.zeros((2, 4)))
        self.assertEqual(cert.rank, 0)
        self.assertAlmostEqual(cert.witness(g, np.ones((2, 4)))["half_gap"], 2.)
        self.assertTrue((cert.evaluate(g, np.ones((2, 4)))["gain"] == 0.).all())
        with self.assertRaises(ValueError):
            fit(g, g, [0., 1.]).witness(g, g)
        with self.assertRaises(ValueError):
            fit(g, g, weights=[0., 0.])
        with self.assertRaises(ValueError):
            fit(g, g, weights=[1., -1.])


if __name__ == "__main__":
    unittest.main()
