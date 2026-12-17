"""Synthetic invariants for the LDC extension and the paired development audit."""
import unittest
from .ldc_confirm import (np, panel, reference, partition, SEEDS, ARMS, PRIMARY,
                          STOP, START, summarize)
from .hxldc_operator import one_fit
from .ldc_profile import sites, orders, predict, one_sided


def fixture(layout='full'):
    rng = np.random.default_rng(301)
    q = np.array([(a, b) for a in (.1, .24, .74, .83) for b in (.15, .36, .67, .86)])
    x = rng.normal(size=(19, 12, 3))
    x[:, :, :2] = 0.
    level = np.exp(rng.standard_normal((16, 1))*.25)
    base = np.exp(rng.standard_normal((1, len(q)))*.1)
    y = np.stack([rng.uniform(.8, 1.2, (16, len(q))), level**2*base, level*base**2], axis=2)
    s = reference(dict(panel(x[:16], q), y=y), 31009, layout)
    z = panel(x[16:], np.array([[.31, .52], [.65, .39], [.5, .5]]))
    return s, z


class TestLdcProfile(unittest.TestCase):
    def test_permuted_channels(self):
        for layout in ('full', 'complement', 'fixed'):
            s, z = fixture(layout)
            order = [2, 0, 1]
            t = dict(s, y=s['y'][..., order])
            for support, power in [(s, [0., 0., 1.]), (t, [1., 0., 0.])]:
                _, inv, _ = sites(support, z, True)
                np.testing.assert_array_equal(orders(support, inv), power)
            out = predict(s, z, *ARMS[PRIMARY])
            flip = predict(t, z, *ARMS[PRIMARY])
            np.testing.assert_allclose(out[..., order], flip, rtol=1.e-7, atol=1.e-7)
            self.assertEqual(out[0, -1, 2], 0.)

    def test_no_paired_channels(self):
        s, z = fixture()
        s['y'][:] = 1.
        _, inv, _ = sites(s, z, True)
        self.assertFalse(orders(s, inv).any())

    def test_quadratic_relation_does_not_identify_a_zero_center(self):
        s, z = fixture()
        level = np.linspace(1., 2., len(s['y']))[:, None]
        s['y'][..., 1] = level**2
        s['y'][..., 2] = level
        _, inv, _ = sites(s, z, True)
        self.assertEqual(orders(s, inv)[2], 1.)
        # A spatially constant positive field satisfies exactly the same law
        # across drivers but is not zero at the center. Document this failure
        # explicitly so the lift is not interpreted as an identifiability proof.
        pred = predict(s, z, *ARMS[PRIMARY])
        self.assertEqual(pred[0, -1, 2], 0.)
        self.assertGreaterEqual(s['y'][..., 2].min(), 1.)

    def test_no_target_labels(self):
        s, z = fixture()
        for kw in (dict(y=None), dict(sy=np.ones((len(z['q']), 1, 1))),
                   dict(sx=np.ones((len(z['q']), 1, 2)))):
            with self.assertRaises(ValueError):
                predict(s, dict(z, **kw), *ARMS[PRIMARY])

    def test_press_and_batch_consistency(self):
        s, z = fixture('complement')
        q, inv, bank = sites(s, z, True)
        t = dict(s, y=s['y'].copy())
        t['y'][0] += 1.
        np.testing.assert_allclose(bank[:, 0], sites(t, z, True)[2][:, 0], atol=1.e-9)
        first = {k: v[:1] for k, v in z.items()}
        full = predict(s, z, *ARMS[PRIMARY])
        np.testing.assert_allclose(full[:1], predict(s, first, *ARMS[PRIMARY]), atol=1.e-9)
        self.assertFalse(one_sided(q))
        self.assertTrue(one_sided(q[q[:, 0] < .5]))

    def test_legacy_equivalence(self):
        for layout in ('full', 'fixed', 'complement'):
            s, z = fixture(layout)
            old = next(value for name, value in one_fit(s, z, 0, trace=True)
                       if name == 'stretch_point_wall')
            new = predict(s, z, *ARMS['end_stretch'])
            np.testing.assert_allclose(old, new, rtol=1.e-7, atol=1.e-8)

    def test_disjoint_and_decomposition(self):
        a, b = partition(np.arange(STOP))
        self.assertEqual(len(a), START)
        self.assertEqual(len(b), STOP-START)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(SEEDS), len(set(SEEDS)))
        from .hxldc_challenge import partition as older
        self.assertEqual(a, sum(older(np.arange(STOP)), []))
        y = np.arange(36.).reshape(3, 4, 3)
        sd = np.array([2., 3., 4.])
        m = summarize('m', y, .1, np.zeros_like(y), sd, {})
        np.testing.assert_allclose(np.mean((y/sd)**2, axis=(0, 1)),
                                   np.add(m['template_mse'], m['variation_mse']))


if __name__ == '__main__':
    unittest.main()
