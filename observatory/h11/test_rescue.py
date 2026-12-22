"""Synthetic checks for the expanded station menu."""
import unittest
import numpy as np
from observatory import design
from . import policy, rescue, stress


class Rescue(unittest.TestCase):
    def test_invisible(self):
        p = policy.Policy(np.zeros(6))
        union = rescue.ids(np.unique(p.layouts.reshape(-1,2),axis=0))
        delta, _ = stress.hidden(p.layouts)
        target = (delta[1]-delta[0])[stress.CENTER]
        h = rescue.hidden(379,union).ravel()
        self.assertEqual(abs(h[rescue.blocks(union)]).max(),0.)
        self.assertGreater(abs(h[:1500]).max(),.01)
        np.testing.assert_allclose(h[-16:]*np.sign(h[-16:]@target),target,atol=1.e-8)

    def test_greedy(self):
        f = np.random.default_rng(993).normal(size=(1516,40))
        pilot = list(range(10))
        layout = rescue.pick(f,pilot,.5)
        self.assertEqual(layout[:10],pilot)
        design._check(design.SITES[layout])
        # Recompute the final choice directly from all noisy observations.
        def error(j):
            ids = layout[:14]+[j]
            op = rescue.reader(f,ids,.5)
            return np.sum((op@f[rescue.blocks(ids)]-f[-16:])**2)+.25*np.sum(op**2)
        self.assertEqual(layout[-1],min(set(range(300))-set(layout[:14]),key=error))

    def test_twins(self):
        rng = np.random.default_rng(117)
        f = rng.normal(size=(1516,100))
        bg, h = rng.normal(size=(2,1516,8))
        layout = list(range(15))
        op = rescue.reader(f,layout,.1)
        def mse(z):
            return np.mean((op@z[:75]-z[-16:])**2)
        direct = .5*(mse(bg+h)+mse(bg-h))+.01*np.sum(op**2)/16.
        scores = rescue.evaluate(f,[layout],h,bg,.1)
        self.assertAlmostEqual(direct,scores[0,-1]**2)


if __name__ == "__main__":
    unittest.main()
