import unittest
import numpy as np
from interval46.geometry import points
from .geometry import CROSS, DEV, TEST, CORE, UNSEEN, ACTIVE, PAIRS
from .purchase import extract, buy


class Geometry(unittest.TestCase):
    def test_every_layout(self):
        self.assertEqual(CROSS.sites()[:25], tuple((i - 10, j - 10) for i, j in points("Cross")))
        self.assertEqual(len(set(DEV)), 240)
        self.assertTrue(set(UNSEEN).isdisjoint(DEV))
        for layout in DEV + TEST:
            self.assertEqual(len(set(map(tuple, layout.view()))), 75)
            xy = np.asarray(layout.sites()[:16], int)
            dist = np.max(np.abs(xy[:, None] - np.asarray(CORE)), -1)
            self.assertEqual(dist.min(), layout.gap)
            self.assertFalse(set(layout.sites()).intersection(CORE))

    def test_fix_core_move_only_inner_ring(self):
        w = np.random.default_rng(9).normal(size=(2, 11, 128, 128))
        x0, y0 = extract(w, (64, 64), 3, ACTIVE[0])
        for layout in TEST:
            x, y = extract(w, (64, 64), 3, layout)
            np.testing.assert_array_equal(y, y0)
            if layout in ACTIVE:
                np.testing.assert_array_equal(x[:, :, [4, 5, 24]], x0[:, :, [4, 5, 24]])
            for lag in range(3):
                packet, ids = buy(x, layout, lag, .05)
                self.assertEqual(packet.values.shape, (2, 75))
                self.assertFalse(ids.any())
                expected = x[:, np.asarray(layout.times(lag)) + 10][:, :, list(layout.ids())]
                np.testing.assert_array_equal(packet.values, expected.astype("f").reshape(2, -1))
                np.testing.assert_allclose(packet.coordinates[0], layout.view() * [1, 1, .05])
                _, _ = buy(x, layout, lag, .05, condition="noisy")
                m, _ = buy(x, layout, lag, .05, condition="missing")
                self.assertTrue((m.available.sum(1) == 60).all())

    def test_no_side_channel(self):
        x = np.random.default_rng(91).normal(size=(45, 11, 33)).astype("f")
        def chooser(common, xy, time):
            self.assertEqual(common.shape, (45, 3, 23))
            self.assertTrue(common.flags.owndata)
            self.assertEqual(xy.shape, (33, 2))
            self.assertEqual(time.shape, (45, 3))
            out = np.arange(len(common))
            common[:] = np.nan
            return out
        for layout in ACTIVE:
            a, ids = buy(x, layout, 2, 3., chooser)
            alt = x.copy()
            alt[:, -2:, :] = np.nan
            for i, pair in enumerate(PAIRS):
                for j in range(10):
                    if j not in pair:
                        alt[i, :, 23 + j] = np.nan
                np.testing.assert_array_equal(a.values[i].reshape(3, 25)[:, -2:],
                    x[i, np.asarray(layout.times(2)) + 10][:, 23 + np.asarray(pair)])
            b, other = buy(alt, layout, 2, 3., chooser)
            np.testing.assert_array_equal(ids, other)
            np.testing.assert_array_equal(a.values, b.values)
            self.assertRaises(ValueError, buy, x, layout, 0, 1., lambda *_: np.full(45, 45))
            self.assertRaises(ValueError, buy, x, layout, 0, 1., lambda *_: np.zeros(45) - 1)
