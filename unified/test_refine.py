"""Data-free invariants and local train/val-only comparisons."""
import unittest
from unittest.mock import patch

import numpy as np

from . import fields, refine


class RefineTest(unittest.TestCase):
    def test_affine_invariance_including_wall_queries(self):
        grids = {}
        for n in refine.LEVELS:
            x, y = fields._grid(n+2).transpose(2, 0, 1)
            grids[n] = np.stack((2.+3.*x-y, x+y), axis=-1)
        q = np.vstack((np.random.default_rng(87).random((97, 2)),
                       [[0., 0.], [0., .88], [1., 1.], [.7, 0.]]))
        actual = refine.from_grids(grids, q)
        expected = 2.+3.*q[:, 0]-q[:, 1]
        np.testing.assert_allclose(actual, np.broadcast_to(expected[:, None], actual.shape), atol=1.e-6)

    def test_public_budget_order_and_batch_independence(self):
        for task in fields.TASKS:
            d = fields.inputs(task, "train", 8137, 1)
            x, q = d["x"][0], d["q"][0]
            with patch.object(fields, "_solve", wraps=fields._solve) as spy:
                out = refine.approximations(x, q)
                self.assertCountEqual([call.args[1] for call in spy.call_args_list], [8, 12, 18])
            self.assertEqual(out.shape, (80, 6))
            self.assertEqual(out.dtype, np.float32)
            grids = {n: fields._solve(x, n) for n in refine.LEVELS}
            for j, n in enumerate(refine.LEVELS, 1):
                target = fields._sample(grids[n], q)[:, 0]
                np.testing.assert_array_equal(out[:, j], target.astype("f4"))
            with patch.object(fields, "_solve", side_effect=AssertionError("additional solve")):
                piece = refine.from_grids(grids, q[::-3])
            np.testing.assert_array_equal(piece, out[::-3])

    def test_mesh_error_shrinkage(self):
        # The leading coefficient on a smooth manufactured solution is
        # transported by 2/3 of the ideal h^2 Richardson correction.
        h2 = 1./(1.+np.asarray(refine.LEVELS))**2
        q = np.array([[.5, .5], [.2, 0.]])
        trial = np.tile(1.+h2, (len(q), 1))
        got = refine._correct(trial, q, 1.)
        expected = trial[0] + (1./(fields.GRID+1)**2-h2)*(2./3.)
        np.testing.assert_allclose(got[0], expected)
        np.testing.assert_array_equal(got[1], trial[1])

    def test_missing_grids_and_invalid_positions(self):
        x = fields.inputs("Drift", "train", 8809, 1)["x"][0]
        grids = {n: fields._solve(x, n) for n in refine.LEVELS}
        with self.assertRaises(ValueError):
            refine.from_grids({8: grids[8]}, np.array([[.1, .5]]))
        for q in (np.array([[np.nan, 0.]]), np.array([[.5, 1.01]]), np.ones((3, 3))):
            with self.assertRaises(ValueError):
                refine.from_grids(grids, q)


def bench():
    """Exploratory validation. All direct controls have a separate cost."""
    from time import perf_counter
    for task in fields.TASKS:
        errors, costs = [], []
        for seed in (50233, 50269):
            d = fields.generate(task, "val", seed, 64)
            for x, q, y in zip(d["x"], d["q"], d["y"]):
                start = perf_counter()
                grids = {n: fields._solve(x, n) for n in refine.LEVELS}
                middle = perf_counter()
                got = refine.from_grids(grids, q)
                end = perf_counter()
                timing = [end-start, end-middle]
                predictions = [got[:, 0]]
                for n in (18, 22, 24):
                    start = perf_counter()
                    predictions.append(fields._sample(fields._solve(x, n), q)[:, 0])
                    timing.append(perf_counter()-start)
                errors.append(np.sqrt(np.mean((np.column_stack(predictions)-y)**2, axis=0)))
                costs.append(timing)
        e = np.asarray(errors)
        print(task, "mean RMSE (refined, 18, 22, 24)", e.mean(0),
              "median ms (refined total, post only, 18, 22, 24)", 1000.*np.median(costs, 0),
              "wins", (e[:, :1] < e).sum(0),
              "ratio to 18 by regime", [e[i::4, 0].mean()/e[i::4, 1].mean() for i in range(4)])


if __name__ == "__main__":
    import sys
    if "--bench" in sys.argv:
        bench()
    else:
        unittest.main()
