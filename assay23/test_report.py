"""Checks for secondary summaries using synthetic cluster statistics only."""
from pathlib import Path
import csv
import numpy as np
import tempfile
import unittest

from . import analysis_report as A


class Comparison(unittest.TestCase):
    def setUp(self):
        self.names = ["New", *A.ANALYTIC, *A.NETWORKS, *A.PRIOR]
        self.designs = ["pilot", "one", "two"]
        self.budgets = ["time", "step"]
        self.titles, self.comps = A.columns(self.names, self.designs)
        self.m = len(self.names)
        self.cell = np.random.default_rng(931).uniform(.55, 1.5, (2, 3, self.m, 4, 6))

    def test_reselection_and_seed_pairing(self):
        a = self.cell
        w = np.array([[.5, 0, 0, .5], [0, 0, 1, 0]])
        u = np.array([[0, 1., 0, 0, 0, 0], [0., 0, .5, .5, 0, 0]])
        x = A.paired(a, self.comps, w, u, block=1)
        y = A.paired(a, self.comps, w, u, block=999)
        np.testing.assert_allclose(x, y, atol=1.e-12)
        for i in range(2):
            for j, sw in enumerate([np.full(4, .25), w[i]]):
                v = np.einsum("bdmsn,s,n->bdm", a, sw, u[i])
                idx = [k for k, (f, d, _, _) in enumerate(self.comps)
                       if (f, d) == ("all", "expanded")][0]
                want = np.array([100. * (1. - t[0, 0]/t.ravel()[1:].min()) for t in v])
                np.testing.assert_allclose(x[i, j, :, idx], want, atol=1.e-12)

    def test_family_rules(self):
        x = np.ones_like(self.cell)
        x[:, 0, 0] = .75
        x[:, 1, 0] = .25
        x[:, 2, self.names.index("Trace")] = .5
        x[:, 0, self.names.index("DeepONet")] = .9
        x[:, 0, self.names.index("Flow.Free")] = .6
        rows = list(A.describe(self.names, self.designs, self.budgets, [1.], {"one": x}, 37))
        r = {(v["family"], v["design"]):v for v in rows if v["panel"] == "one"}
        self.assertAlmostEqual(r["analytic", "pilot"]["gain_pct"], 25.)
        self.assertAlmostEqual(r["conventional", "pilot"]["gain_pct"], 100./6.)
        self.assertAlmostEqual(r["all", "pilot"]["gain_pct"], -25.)
        self.assertAlmostEqual(r["all", "expanded"]["gain_pct"], -200.)
        self.assertAlmostEqual(r["conventional", "expanded"]["gain_pct"], -50.)
        self.assertEqual(r["Trace", "pilot"]["rival"], "pilot::Trace")
        self.assertEqual(r["Trace", "expanded"]["rival"], "two::Trace")
        self.assertEqual(r["neural", "pilot"]["clusters_won"], 6)
        self.assertEqual(r["analytic", "pilot"]["seeds_won"], 4)
        self.assertEqual(r["all", "pilot"]["all_seeds"], 0)
        self.assertEqual(r["conventional", "expanded"]["rivals"], (13+16)*3)
        self.assertEqual(r["all", "expanded"]["rivals"], 3*self.m-1)

    def test_delete_one_reselects(self):
        p, _ = A.point(self.cell, self.comps)
        v = A.margins(self.cell, self.comps, self.titles)
        omission = np.stack([A.point(np.delete(self.cell, i, -1), self.comps)[0] for i in range(6)])
        for j in range(2):
            for k in range(len(self.comps)):
                self.assertAlmostEqual(v[j, k]["delete_lo"], omission[:, j, k].min())
                self.assertAlmostEqual(v[j, k]["delete_hi"], omission[:, j, k].max())
                self.assertTrue(np.isfinite(p[j, k]))

    def test_macro_and_export(self):
        p = self.cell.copy()
        p[:, :, 0] *= .4
        result = list(A.describe(self.names, self.designs, self.budgets,
                                  [.25, .75], {"a": self.cell, "b": p}, 103))
        self.assertEqual(len(result), 2*4*7*3)
        points = np.stack([A.point(x, self.comps)[0] for x in (self.cell, p)])
        actual = [r["gain_pct"] for r in result if r["panel"] == "macro"]
        np.testing.assert_allclose(actual, (.25*points[0]+.75*points[1]).ravel())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "main.csv"
            A.write(dest, [row for row in result if row["family"] == "all"])
            A.verify(dest.parent, result)
            with dest.open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2*4*3)
            with self.assertRaises(FileExistsError):
                A.write(dest, result)
            with self.assertRaises(ArithmeticError):
                A.verify(dest.parent, result[:-1])
