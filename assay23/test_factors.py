"""Exact synthetic phase, power, sign and nonoverlap checks."""
import unittest
import numpy as np
from . import analysis_factors as F


class Factors(unittest.TestCase):
    def test_phase_reversal(self):
        x = np.array([1.j, 1.+2.j])
        y = np.array([2.j, 3.-1.j])
        flip = F.factors(-x, -y, x, y)
        self.assertAlmostEqual(flip["skill"], -300.)
        self.assertAlmostEqual(flip["anchor"], 400.)
        self.assertAlmostEqual(flip["transit"], 0.)
        self.assertAlmostEqual(flip["relative_cos"], 1.)
        self.assertAlmostEqual(flip["far_cos"], -1.)
        self.assertAlmostEqual(flip["replace_anchor"], 100.)
        transit = F.factors(x, -y, x, y)
        self.assertAlmostEqual(transit["transit"], 400.)
        self.assertAlmostEqual(transit["anchor"], 0.)
        amp = F.factors(x, 3*y, x, y)
        self.assertAlmostEqual(amp["amplitude"], 400.)
        self.assertAlmostEqual(amp["anchor"], 0.)

    def test_unresolved(self):
        v = np.ones(16)
        a = F.factors(v*0, 2*v, v, v)
        self.assertEqual(a["eligible"], 0.)
        self.assertEqual(a["far_cos"], "")
        self.assertEqual(a["unresolved"], 100.)
        self.assertEqual(a["skill"], 0.)
        self.assertEqual(F.factors(v, v, v, 0*v)["skill"], "")

    def test_parseval(self):
        x = np.random.default_rng(7431).normal(size=(17, 7, 4))
        f = F.spectrum(x)
        np.testing.assert_allclose((np.abs(f)**2).sum(-1), (x*x).sum(-1), rtol=1.e-14)
        q = np.array([1.,0.,-1.,0.])
        np.testing.assert_allclose(F.spectrum(q), [0, np.sqrt(2.), 0])
        a = np.random.default_rng(89451).normal(size=(8,500))
        b = np.random.default_rng(164).normal(size=(8,500))
        z = list(F.diagnostic(a, b))
        self.assertEqual(len(z), 22)
        for row in z:
            self.assertAlmostEqual(row["skill"] + sum(row[k] for k in
                                  ("unresolved", "amplitude", "anchor", "transit")), 100.)
        ar, br = [F.rays(F.grid(v)) for v in (a, b)]
        for row in z:
            if row["mode"] == "full" and row["kind"] == "rays":
                j = row["far"]-1
                e = np.linalg.norm(ar[:,:,j]-br[:,:,j])**2
                t = np.linalg.norm(br[:,:,j])**2
                self.assertAlmostEqual(row["skill"], 100*(1.-e/t))

    def test_annuli_are_disjoint(self):
        z = np.zeros((3, 5, 10, 10))
        z[:, :, 3:7, 3:7] = 1.
        annuli = [(u, v) for k,u,v in F.series(z.reshape(3,500)) if k[0] == "annulus"]
        self.assertEqual(len(annuli), 3)
        for u,v in annuli:
            self.assertTrue((u == 0.).all())
            np.testing.assert_allclose(v[:, 0], 2.)
