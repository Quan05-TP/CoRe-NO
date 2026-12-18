import unittest
import numpy as np

from .game import solve, robust
from .operator import predict, split, join
from .calibrate import apply, direction, threshold
from . import twins


class GameTests(unittest.TestCase):
    def test_simplex_center_and_offsets(self):
        y = np.array([[0.,0.],[1.,0.],[0.,1.]])
        g = solve(y)
        np.testing.assert_allclose(g.action, [.5,.5], atol=2e-7)
        self.assertAlmostEqual(g.upper, .25)
        self.assertLessEqual(g.lower, .25+1e-12)
        self.assertLess(g.upper-g.lower, 1e-7)
        g = solve(np.array([[-1.],[1.]]), [1., 0.])
        self.assertAlmostEqual(g.action.item(), .25)
        self.assertAlmostEqual(g.upper, .5625)
        self.assertAlmostEqual(solve([[3.],[3.]], [2.,1.]).upper, -1.)
        with self.assertRaises(ValueError):
            solve([[np.nan]])

    def test_conflicting_actions_and_twins(self):
        pair = twins.generate()["y"].reshape(2,-1)
        anchor = pair.mean(0)
        a, info = robust(pair, anchor, pair)
        self.assertTrue(info["conflict"])
        self.assertAlmostEqual(info["regret_lower"], twins.lower_bound(pair)["mse"])
        np.testing.assert_allclose(a, anchor, atol=1e-8)
        y = np.array([[2.],[4.]])
        a, info = robust(y, np.array([0.]), [])
        self.assertAlmostEqual(a.item(), 2.)
        self.assertAlmostEqual(info["guaranteed_gain"], 4.)

    def test_every_convex_combination(self):
        rng = np.random.default_rng(75)
        for n in (1,2,9,18):
            y = rng.normal(size=(n,17))
            anchor = rng.normal(size=17)
            rivals = rng.normal(size=(5,17))
            a, log = robust(y,anchor,rivals)
            q = rng.dirichlet(np.ones(n),50) @ y
            gain = np.mean((q-anchor)**2-(q-a)**2,1)
            self.assertGreaterEqual(gain.min()+1e-10, log["guaranteed_gain"])
            self.assertGreaterEqual(log["guaranteed_gain"], -1e-12)

    def test_no_peeking(self):
        from evolve import panel
        q = np.random.default_rng(80).normal(size=(3,5,20,20))
        actions, _ = predict(q)
        q[:, :, ~panel.MASK] = np.nan
        q[1:] = 1
        alt, _ = predict(q)
        for arm in actions:
            np.testing.assert_allclose(actions[arm][0], alt[arm][0], atol=1e-9)
            np.testing.assert_allclose(alt[arm][1:], 1., atol=1e-8)
            np.testing.assert_allclose(join(*split(actions[arm])),actions[arm], atol=1e-11)

    def test_direction(self):
        a = np.zeros((2,2))
        b = np.array([[2.,2.],[1.,1.]])
        truth = np.array([[3.,3.],[-1.,-1.]])
        length, s = direction(a,b,truth)
        np.testing.assert_allclose(length, [2,1])
        np.testing.assert_allclose(s,[3,-1])
        x, fraction = apply(a,b,np.array([1.,-.2]))
        np.testing.assert_allclose(x, [[1.,1.],[0.,0.]])
        np.testing.assert_allclose(fraction,[.5,0.])
        self.assertEqual(threshold(np.arange(48),.1),3)
