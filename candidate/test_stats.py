"""Synthetic checks only, with no held-out trajectories or labels."""
import json
import unittest

import numpy as np

from chronos import report
from .stats import compare, _weights


class Paired(unittest.TestCase):
    def test_same_as_chronos(self):
        labels = [f"RB-Rayleigh_{k}_Prandtl_1e-1-{i:03d}"
                  for k in range(2, 8) for i in range(1+(k%3))]
        values = np.random.default_rng(71).uniform(.1, 3., size=(4,8,len(labels)))
        x = dict(zip("ABCD", values))
        r = compare("RB", labels, x, "A", ["B","C","D"], 700)
        baseline, n = report._draw("RB",labels,values,700)
        ratio = report._contrast(baseline,0,[1,2,3])
        self.assertEqual(r["blocks"], n)
        adjusted = []
        for k, label in (("main",""), ("block","block_"), ("crossed","crossed_")):
            gain = 100*(1-ratio[k])
            adjusted.append(np.quantile(gain,.0125))
            np.testing.assert_allclose(np.quantile(gain,[.025,.975]),
                                       [r[label+"lo95"],r[label+"hi95"]],atol=1e-10)
        self.assertAlmostEqual(r["adjusted_lower"], min(adjusted))
        self.assertEqual(r["seed_wins"], int((ratio["seed"] < 1).sum()))
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))

    def test_reselection_per_seed_and_draw(self):
        labels = [str(i) for i in range(6)]
        x = np.ones((8,6))
        b = x * np.array([.5, .5, .5, 2., 2., 2.])
        c = b[:, ::-1]
        scores = dict(A=x, B=b, C=c)
        full = compare("CFD", labels, scores, "A", ["B","C"], 700)
        self.assertAlmostEqual(full["gain_pct"], 20.)
        self.assertLessEqual(full["hi95"], 20.+1e-10)
        self.assertLess(full["lo95"], 0.)
        self.assertFalse(full["stable"])
        self.assertEqual(full["lo95"], full["block_lo95"])
        b = x.copy()
        b[:4] *= .5
        b[4:] *= 2.
        full = compare("Acoustic", labels, dict(A=x,B=b,C=b[::-1]), "A", ["B","C"], 300)
        self.assertEqual(full["seed_wins"], 0)
        self.assertFalse(full["stable"])
        self.assertLess(full["crossed_lo95"], full["lo95"])

    def test_external_blocks(self):
        x = np.ones((8,6))
        for task in ("Gray", "Active"):
            labels = tuple(task+"-test-a-1-"+str(i) if i < 4 else task+"-test-a-2-"+str(i)
                           for i in range(6))
            ans = compare(task, labels, dict(p=x, r=x*2), "p", ["r"], 400)
            self.assertEqual(ans["blocks"], 2)
            self.assertEqual(ans["n"], 6)
            self.assertEqual(ans["seed_wins"], 8)
            self.assertTrue(ans["stable"])
            self.assertAlmostEqual(ans["adjusted_lower"], 50.)
            _, _, w, _ = _weights(task, labels, 400)
            np.testing.assert_allclose(w.sum(1),1.)
            np.testing.assert_array_equal(w[:,0],w[:,3])
            self.assertTrue((w[:,0] != w[:,4]).any())

    def test_reject_bad_inputs_and_ties(self):
        x = np.ones((8,3))
        ids = ["A","B","C"]
        def run(arms, refs=("r",)):
            return compare("CFD", ids, arms,"p",refs,200)
        self.assertFalse(run(dict(p=x,r=x))["stable"])
        self.assertEqual(run(dict(p=x,r=x))["seed_wins"],0)
        for bad in [x[:7], -x, x*np.nan, x*0]:
            with self.assertRaises(ValueError):
                run(dict(p=x,r=bad))
        for refs in ((),("r","r"),("p",),("z",)):
            with self.assertRaises(ValueError):
                run(dict(p=x,r=x),refs)
        with self.assertRaises(ValueError):
            compare("Active", ["one-1","one-2","one-3"], dict(p=x,r=x), "p", ["r"])
