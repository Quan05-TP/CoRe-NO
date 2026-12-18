"""Fixed-work checks for the flux-defect predictor on synthetic development data."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np

from . import defect, fields


def _inputs(task, i=0):
    d, _ = fields._observations(task, "train", 12101, i+1)
    return d["x"][i], d["q"][i]


class DefectTest(unittest.TestCase):
    def test_two_residuals_one_coarse_initialization_no_fine_solve(self):
        for task in fields.TASKS:
            with self.subTest(task=task), ExitStack() as stack:
                x, q = _inputs(task)
                # Do not call any labeled or generic solution path, including
                # the original direct solver, when building the six features.
                for name in ("generate", "_solve", "spsolve", "coarse"):
                    stack.enter_context(patch.object(fields, name,
                                        side_effect=AssertionError("unexpected solve")))
                def watch(module, name):
                    return stack.enter_context(patch.object(module, name,
                                                           wraps=getattr(module, name)))
                initial = watch(defect, "_initial")
                pair = watch(defect, "_pair")
                residual = watch(defect, "_defect")
                factor = watch(defect, "splu")
                assemble = watch(fields, "_system")
                got = defect.approximations(x, q)
                self.assertEqual((defect.N, defect.M), (18, 36))
                self.assertEqual((initial.call_count, pair.call_count, residual.call_count),
                                 (1, 2, 2))
                self.assertIs(pair.call_args_list[0].args[2], pair.call_args_list[1].args[2])
                c = 2 if task == "Exchange" else 1
                self.assertEqual([call.args[0] for call in assemble.call_args_list], [18]*c)
                # Nonlinear coarse Newton steps may refactor the small system.
                self.assertGreaterEqual(factor.call_count, 1)
                self.assertLessEqual(factor.call_count, 17 if task == "Radiant" else 1)
                for call in factor.call_args_list:
                    self.assertEqual(call.args[0].shape, (c*18**2, c*18**2))
                self.assertEqual(got.shape, (len(q), 6))
                self.assertEqual(got.dtype, np.float32)
                self.assertTrue(np.isfinite(got).all())

    def test_face_residual_and_diagonal_match_independent_matrix(self):
        n = defect.M
        coords, center, *_ = fields._stencil(n)
        rng = np.random.default_rng(814)
        for task in fields.TASKS:
            with self.subTest(task=task):
                tokens, _ = _inputs(task)
                z = fields._sample(tokens.astype(float).reshape(16, 16, 14), coords)
                z = z.reshape(-1, fields.X_DIM)
                c = 2 if task == "Exchange" else 1
                flux = defect._flux(z, c)
                # The direct solve is only a numerical reference in this
                # test. A perturbed state also checks the nonzero residual.
                exact = fields._solve(tokens, n).transpose(2, 0, 1)[:c].copy()
                residual, _ = defect._defect(exact, flux)
                self.assertLess(np.max(np.abs(residual)), 2.e-6)
                state = exact.copy()
                state[:, 1:-1, 1:-1] += rng.normal(scale=.2, size=(c, n, n))
                residual, step = defect._defect(state, flux)
                for j in range(c):
                    matrix, rhs = fields._system(n, z, j)
                    u = state[j, 1:-1, 1:-1].ravel()
                    sink = z[center, 7]*np.abs(u)**3
                    expected = rhs-matrix@u-sink*u
                    if c == 2:
                        expected += z[center, 8]*state[1-j, 1:-1, 1:-1].ravel()
                    diag = matrix.diagonal()+4.*sink
                    np.testing.assert_allclose(residual[j].ravel(), expected, atol=1.e-9)
                    np.testing.assert_allclose(step[j].ravel(), expected/diag, atol=1.e-12)

    def test_lift_order_band_identity_and_chunking(self):
        for task in fields.TASKS:
            with self.subTest(task=task):
                x, q = _inputs(task, 2)
                p = defect.approximations(x, q)
                coarse = fields._solve(x, 18)
                np.testing.assert_allclose(p[:, 3], fields._sample(coarse, q)[:, 0], atol=1.e-6)
                np.testing.assert_allclose(p[:, 1], p[:, 4]+p[:, 5]-p[:, 0], atol=3.e-7)
                np.testing.assert_array_equal(defect.approximations(x, q[::-3]), p[::-3])
                self.assertGreater(np.max(np.abs(p[:, 2]-p[:, 1])), 1.e-8)
        for transfer in defect._maps():
            np.testing.assert_allclose(transfer@np.ones(20), np.ones(38))
            np.testing.assert_allclose(transfer@np.linspace(0., 1., 20), np.linspace(0., 1., 38))

    def test_invalid_positions_and_tokens(self):
        x, q = _inputs("Drift")
        for invalid in (np.array([[0., .5]]), np.array([[.5, .5]]), q*np.nan, q[:, 0]):
            with self.assertRaises(ValueError):
                defect.approximations(x, invalid)
        for invalid in (x[:-1], x*np.nan):
            with self.assertRaises(ValueError):
                defect.approximations(invalid, q)


if __name__ == "__main__":
    unittest.main()
