import unittest

import numpy as np

from resolve import design


class DesignTest(unittest.TestCase):
    def test_all_exterior_exchanges_once(self):
        x, y = design.library()
        menu = design._menu(x)
        self.assertEqual(x.shape, (16, 5, 300))
        self.assertEqual(y.shape, (16, 2, 100))
        self.assertEqual(menu.shape, (4276, 15))
        self.assertEqual(len(np.unique(np.sort(menu, axis=1), axis=0)), len(menu))
        np.testing.assert_array_equal((menu[1:] != menu[0]).sum(1), 1)
        self.assertTrue((np.diff(np.sort(menu, axis=1), axis=1) > 0).all())
        self.assertFalse(design.OUTSIDE[5:15, 5:15].any())

    def test_finite_game(self):
        data = design.library()
        x, y = data
        menu, choices, scores = design.choose(x, y)
        truth = design.targets(y)["joint"]
        self.assertEqual(len(np.unique(x[:, :, :15].reshape(16, -1), axis=0)), 1)
        for i in choices.values():
            predicted = design.transfer(menu[i], data, x)
            actual = ((predicted - truth)**2).mean(1).max()
            self.assertAlmostEqual(actual, scores["joint"][i, 1])
        a, b = choices["ring"], choices["target"]
        for values in scores.values():
            self.assertLess(values[b, 1]-values[:, 0].min(), 1.e-10)
            # Disjoint target strips have squared amplitudes 0.45², 1², 0.6².
            # Measuring the middle one leaves 0.5625 / 1.5625 of the risk.
            self.assertAlmostEqual(values[b, 1]/values[a, 1], .36)
            self.assertAlmostEqual(values[choices["variance"], 1], values[a, 1])

    def test_source_only_decoder(self):
        train = design.library()
        menu, choices, scores = design.choose(*train)
        query, truth = design.library(held=True)
        selected = menu[choices["target"]]
        pred = design.transfer(selected, train, query)
        invisible = query.copy()
        invisible[:, :, np.setdiff1d(np.arange(300), selected)] = np.nan
        np.testing.assert_array_equal(pred, design.transfer(selected, train, invisible))
        frozen = design.summary()["frozen_worst_joint"]
        self.assertLess(frozen["held"]["target"], frozen["held"]["ring"])
        self.assertGreater(frozen["shifted"]["target"], frozen["shifted"]["ring"])
