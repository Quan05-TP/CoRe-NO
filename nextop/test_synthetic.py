"""Small single-thread tests. No independent holdout fields are solved."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import unittest
from unittest.mock import patch
import numpy as np

from . import synthetic as s


class SyntheticTest(unittest.TestCase):
    def test_prefix_replay_and_disjoint_support(self):
        groups = set()
        for task in s.TASKS:
            train = list(s.generate(task, "train", s.SEED, 3))
            val = list(s.generate(task, "val", s.SEED, 2))
            repeated = list(s.generate(task, "train", s.SEED, 2))
            for a, b in zip(train, repeated):
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
            exterior = set()
            for split, rows in (("train", train), ("val", val)):
                for row in rows:
                    s._check_row(task, split, row)
                    self.assertNotIn(row["group"], groups)
                    groups.add(row["group"])
                    xy = set(map(tuple, row["q"]))
                    if split == "train":
                        exterior.update(xy)
                    else:
                        self.assertFalse(xy & exterior)
            self.assertFalse(np.array_equal(train[0]["q"], train[1]["q"]))
            self.assertTrue(np.array_equal(val[0]["q"], val[1]["q"]))

    def test_physical_and_spatial_operator_consistency(self):
        rng = np.random.default_rng(201)
        n = 13
        k = np.exp(rng.normal(size=(n, n)))
        u = rng.normal(size=(n, n))
        edge = rng.normal(size=(2, n))
        op = s._assemble(k)
        rhs = s._lift(k, edge)-op.matrix@u.ravel()
        np.testing.assert_allclose(rhs.reshape(n, n), s._divergence(k, u, edge),
                                   atol=1.e-11, rtol=1.e-12)
        self.assertEqual((op.matrix-op.matrix.T).nnz, 0)
        self.assertGreater(u.ravel() @ (op.matrix@u.ravel()), 0.)
        self.assertLessEqual(float(abs(op.matrix).sum(axis=1).max()), op.bound+1.e-10)

    def test_solver_and_boundary_checks(self):
        for task in s.TASKS:
            for split in ("train", "val"):
                row, diag = s._record(task, split, s.SEED, 0, audit=True)
                self.assertLess(diag["residual"], 1.e-10)
                self.assertLess(diag["boundary"], 1.e-12)
                u, _ = s.solve(task, row["x"])
                i, j = np.floor(s.GRID*row["q"]).astype(int).T
                np.testing.assert_array_equal(row["y"][:, 0], u[j, i].astype("f4"))
                if task == "Pulse":
                    self.assertLess(diag["cfl_squared_bound"], 4.)
                    self.assertLess(diag["energy_balance"], 1.e-10)
                    with self.assertRaisesRegex(ValueError, "unsafe"):
                        s.solve(task, row["x"], steps=4)
                else:
                    self.assertEqual(diag["maximum_principle"], 0.)

    def test_linear_reversal_and_zero_drive(self):
        for task in s.TASKS:
            x = s.external(task, "train", s.SEED, 3)
            base, _ = s.solve(task, x)
            self.assertGreater(np.linalg.norm(base), .01)
            x[:64, 3] *= -1.
            negative, _ = s.solve(task, x)
            np.testing.assert_allclose(negative, -base, atol=1.e-10)
            x[:64, 3] = 0.
            zero, _ = s.solve(task, x)
            self.assertFalse(zero.any())

    def test_manufactured_solutions(self):
        coarse = s._manufactured(24)
        fine = s._manufactured(48)
        for task in s.TASKS:
            self.assertGreater(coarse[task]/fine[task], 3.5)
            self.assertLess(fine[task], .0002)

    def test_independent_geometry_and_drive_factors(self):
        # Paired comparison on custom random streams, without opening holdout
        # objects. Verify that the only geometry change is a 90-degree rotation.
        for task in s.TASKS:
            (a, _), k = s._contours(task, np.random.default_rng(711), False)
            (b, _), other = s._contours(task, np.random.default_rng(711), True)
            self.assertTrue(np.allclose(k, other))
            c, f = s._geometry(a)
            d, g = s._geometry(b)
            np.testing.assert_allclose(c, d)
            self.assertAlmostEqual(float(f[0]@g[0]), 0., places=10)
            np.testing.assert_allclose(f@f.T, g@g.T, atol=1.e-12)
            t, drive = s._signals(task, np.random.default_rng(911), False)
            tt, shifted = s._signals(task, np.random.default_rng(911), True)
            np.testing.assert_array_equal(t, tt)
            self.assertGreater(np.linalg.norm(drive-shifted), .01)
            self.assertFalse(drive[:, [0, -1]].any())

    def test_input_only_adapters_and_no_implicit_solve(self):
        with patch.object(s, "solve", side_effect=AssertionError("solver called")):
            for task in s.TASKS:
                row = s.inputs(task, "train", s.SEED, 0)
                self.assertNotIn("y", row)
                x, q = row["x"], row["q"]
                self.assertEqual(x.dtype, np.float32)
                tokens, _ = s.model_inputs(x, q)
                flat, _ = s.model_inputs(x, q, "branch")
                np.testing.assert_array_equal(flat.reshape(128, 8), tokens)
                grid, points = s.model_inputs(x, q, "grid")
                np.testing.assert_array_equal(grid[:, :, 2], s.medium(x).astype("f4"))
                np.testing.assert_array_equal(grid[:32, 0, 5], x[:32, 3])
                np.testing.assert_array_equal(grid[:32, 0, 6], x[32:64, 3])
                np.testing.assert_array_equal(points, q)
                self.assertEqual(sorted(s.regime("test", j) for j in range(4)),
                                 sorted(s.REGIMES))

    def test_ambiguity_is_explicit_and_only_for_hidden_coefficients(self):
        for task in s.TASKS:
            a, b = s.ambiguity_pair(task)
            for key in set(a)-{"y"}:
                np.testing.assert_array_equal(a[key], b[key])
            self.assertTrue((a["x"][96:, 5] == 0).all())
            with self.assertRaises(ValueError):
                s.solve(task, a["x"])
            self.assertGreater(np.linalg.norm(a["y"]-b["y"]), 1.e-4)
            self.assertTrue((s.external(task, "val", s.SEED, 0)[96:, 5] > 0).all())

    def test_invalid_requests_rejected(self):
        for task, split, seed, count in (("Unknown", "train", 1, 1), ("Pulse", "bad", 1, 1),
                                         ("Pulse", "train", -1, 2), ("Pulse", "train", 4, True)):
            with self.assertRaises(ValueError):
                list(s.generate(task, split, seed, count))


if __name__ == "__main__":
    unittest.main()
