"""Numerical and data-isolation tests using train and val simulations only.

From research423, run python -B -m unittest unified.test_fields.
For the single-thread generation benchmark run python -B -m unified.test_fields --bench.
"""
import os
if __name__ == "__main__":
    for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_name] = "1"

from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import spsolve

from . import fields


class FieldTest(unittest.TestCase):
    def test_group_independence_and_permanent_center(self):
        all_groups = set()
        for task in fields.TASKS:
            for split, size in (("train", 80), ("val", 144)):
                item = fields.generate(task, split, 9743, 4)
                self.assertEqual(item["x"].shape, (4, 256, 14))
                self.assertEqual(item["q"].shape, (4, size, 2))
                self.assertEqual(item["f"].shape, (4, size, 22))
                self.assertEqual(item["y"].shape, (4, size, 1))
                self.assertEqual(item["w"].shape, (4, size))
                np.testing.assert_allclose(item["w"].sum(1), 1., atol=1.e-6)
                for key in ("x", "q", "f", "y", "w"):
                    self.assertTrue(np.isfinite(item[key]).all())
                self.assertTrue(all_groups.isdisjoint(item["group"]))
                all_groups.update(item["group"])
                self.assertEqual(len(np.unique(item["group"])), 4)
                region = np.abs(item["q"]-.5).max(2) < 1./6.
                self.assertTrue((region == (split == "val")).all())
                for q in item["q"]:
                    self.assertEqual(len(np.unique(q, axis=0)), size)
                self.assertEqual(np.array_equal(item["q"][0], item["q"][1]), split == "val")
        self.assertEqual(tuple(fields.regime("val", i) for i in range(4)), fields.REGIMES)

    def test_input_only_has_no_fine_solve_and_matches_labeled_prefix(self):
        for task in fields.TASKS:
            original = fields._solve
            with patch.object(fields, "_solve", wraps=original) as spy:
                z = fields.inputs(task, "val", 503, 3)
                self.assertNotIn("y", z)
                self.assertEqual([c.args[1] for c in spy.call_args_list], [8]*3)
                old = fields.coarse(task, "val", 503, 3, n=8)
                np.testing.assert_array_equal(old, z["f"][..., :1])
                self.assertTrue(all(call.args[1] < fields.GRID for call in spy.call_args_list))
            labeled = fields.generate(task, "val", 503, 4)
            for key, value in z.items():
                np.testing.assert_array_equal(value, labeled[key][:3])
            # Reconstruct the target from x alone, omitting y and f.
            t = z["x"][1]
            fine = original(t, fields.GRID)[1:-1, 1:-1, 0]
            np.testing.assert_allclose(fine[12:24, 12:24].ravel(),
                                       labeled["y"][1, :, 0], rtol=1.e-6)

    def test_signed_advection_manufactured_second_order(self):
        errors = []
        for n in (8, 16, 32):
            positions, center, *_ = fields._stencil(n)
            x, y = (positions.reshape(-1, 2)[center]*np.pi).T
            u = np.sin(x)*np.sin(y)
            z = np.zeros(((n+2)**2, fields.X_DIM))
            z[:, 2] = 1.
            z[:, 4:6] = [2., -3.]
            z[:, 6] = .5
            z[center, 12] = ((2*np.pi**2+.5)*u +
                             np.pi*(2*np.cos(x)*np.sin(y)-3*np.sin(x)*np.cos(y)))
            a, b = fields._system(n, z, 0)
            errors.append(np.sqrt(np.mean((spsolve(a, b)-u)**2)))
        for coarse, fine in zip(errors[:-1], errors[1:]):
            self.assertGreater(coarse/fine, 3.4)

    def test_residuals_and_exchange_conservation(self):
        n = 18
        coords, center, *_ = fields._stencil(n)
        for task in fields.TASKS:
            for idx in range(4):
                x = fields._tokens(task, "val", 173, idx)
                z = fields._sample(x.reshape(16, 16, 14), coords).reshape(-1, 14)
                state = fields._solve(x, n)
                u, v = state[1:-1, 1:-1].reshape(-1, 2).T
                a, b = fields._system(n, z, 0)
                r = z[center, 7]
                h = z[center, 8]
                res = a@u + r*np.abs(u)**3*u - h*v - b
                self.assertLess(np.linalg.norm(res, np.inf)/(1.+np.linalg.norm(b, np.inf)), 2.e-10)
                if task == "Exchange":
                    d, g = fields._system(n, z, 1)
                    np.testing.assert_allclose(d@v - h*u, g, atol=1.e-10)
                    np.testing.assert_allclose(a@u+d@v-h*(u+v), b+g, atol=1.e-10)
                else:
                    self.assertFalse(v.any())
                if task == "Radiant":
                    self.assertGreaterEqual(state[..., 0].min(), 0.)

    def test_equation_aware_control_improves_on_coarse_features(self):
        for task in fields.TASKS:
            baseline = fields.generate(task, "val", 45, 8)
            refined = fields.coarse(task, "val", 45, 8)
            e0 = baseline["f"][..., :1] - baseline["y"]
            e1 = refined - baseline["y"]
            self.assertLess(np.linalg.norm(e1), .6*np.linalg.norm(e0))

    def test_invalid_requests(self):
        for split, seed, count in (("unknown", 1, 4), ("train", -1, 3), ("val", 2, 0)):
            with self.assertRaises(ValueError):
                fields.inputs(fields.TASKS[0], split, seed, count)
        for n in (0, 1, True, 2.5, fields.GRID, fields.GRID+1):
            with self.assertRaises(ValueError):
                fields.coarse(fields.TASKS[0], "val", 628, 4, n=n)


def bench():
    for task in fields.TASKS:
        tic = perf_counter()
        data = fields.generate(task, "train", 60091, 256)
        fit = perf_counter()
        pred = fields.inputs(task, "val", 60091, 256)
        query = perf_counter()
        refined = fields.coarse(task, "val", 60091, 256)
        end = perf_counter()
        print(dict(task=task, train_data_seconds=round(fit-tic, 3),
                   val_feature_seconds=round(query-fit, 3),
                   stronger_control_seconds=round(end-query, 3),
                   objects=len(data["group"]), points=pred["q"].shape[1],
                   finite=bool(np.isfinite(refined).all())), flush=True)


if __name__ == "__main__":
    import sys
    if "--bench" in sys.argv:
        bench()
    else:
        unittest.main()
