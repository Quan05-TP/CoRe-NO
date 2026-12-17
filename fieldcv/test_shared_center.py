"""Synthetic checks for a shared prediction rule without task identifiers."""
import unittest
from .hxldc_center import np, panel, reference
from .shared_center import (evaluate, predict, reflected, trends, sites, features,
                            support_laws, short_scale)
from .hxldc_operator import one_fit


def fixture(layout='full', channels=5):
    rng = np.random.default_rng(504)
    # Irregular exterior sites with no reflection pairs on identical coordinates.
    q = np.array([(a, b) for a in (.08, .22, .74, .89)
                  for b in (.07, .28, .43, .61, .79, .93)])
    x = rng.normal(size=(20, 18, 4))
    x[:, :, 0] = np.linspace(0., 1., x.shape[1])
    x[:, :, 1] = 0.
    x[:, :, 3] = x[:, :1, 3]
    level = np.linspace(1., 3., 16)[:, None]
    amp = np.linalg.norm(q-.5, axis=1)[None]
    h = np.sin(4*np.pi*q[:, 0])[None]
    st = rng.standard_normal(size=(16, len(q)))
    fields = [level*amp, level**2*(1.+amp**2), level*h, st, np.ones_like(st)]
    y = np.stack(fields[:channels], 2)
    s = reference(dict(panel(x[:16], q), y=y), 52157, layout)
    z = panel(x[16:], np.array([[.5, .5], [.41, .65], [.38, .59], [.61, .4]]))
    return s, z


class SharedTest(unittest.TestCase):
    def test_reject_target_fields(self):
        s, z = fixture()
        for alt in (dict(y=None), dict(ay=None), dict(sx=np.ones((4, 2, 2))),
                    dict(sy=np.zeros((4, 1, 3)))):
            with self.assertRaises(ValueError):
                predict(s, dict(z, **alt))

    def test_general_channel_count_and_permutation(self):
        for layout in ('full', 'fixed', 'complement'):
            s, z = fixture(layout)
            a = predict(s, z)
            perm = np.array([4, 2, 1, 0, 3])
            scale = np.array([.25, 2., -1., 3., 4.])
            b = predict(dict(s, y=s['y'][..., perm]*scale), z)
            self.assertEqual(a.shape, (4, 4, 5))
            np.testing.assert_allclose(a[..., perm]*scale, b, atol=2.e-7)
            s, z = fixture(layout, 1)
            self.assertTrue(np.isfinite(predict(s, z)).all())

    def test_order_requires_spatial_evidence(self):
        s, z = fixture('complement')
        q, inv, v, _ = sites(s, z, 'lag')
        laws = support_laws(s, q, inv, v[0, 16])
        self.assertTrue(laws['lift'][0])
        self.assertFalse(laws['lift'][2])
        # The amplitude companion is still present when both fields have
        # constant spatial magnitude. Neither implies a zero at the center.
        level = np.linspace(1., 2., 16)[:, None]
        s['y'][..., 0] = level
        s['y'][..., 1] = level**2
        q, inv, v, _ = sites(s, z, 'lag')
        laws = support_laws(s, q, inv, v[0, 16])
        self.assertTrue(laws['linear'][0])
        self.assertFalse(laws['lift'][0])
        self.assertTrue(np.all(predict(s, z)[:, 0, 0] > 0))

    def test_batch_and_ref_permutation(self):
        s, z = fixture('complement')
        out = predict(s, z)
        first = {k: v[:1] for k, v in z.items()}
        np.testing.assert_allclose(predict(s, first), out[:1], atol=1.e-8)
        t = {k: v[::-1] for k, v in s.items()}
        np.testing.assert_allclose(out, predict(t, z), atol=1.e-7)

    def test_calibration_excludes_object_and_location(self):
        s, z = fixture('fixed')
        q, _, v, _ = sites(s, z, 'lag')
        t = dict(s, y=s['y'].copy())
        t['y'][3] += 12.
        np.testing.assert_allclose(sites(t, z, 'lag')[2][:, 3], v[:, 3], atol=1.e-9)
        for B, A in (reflected(q, q, 1, 1.), reflected(q, q, 0, -1., False),
                     trends(q, q, 1), short_scale(q, q)):
            self.assertEqual(B.shape, (30, len(q), len(q)))
            np.testing.assert_allclose(np.diagonal(B, axis1=1, axis2=2), 0., atol=1.e-9)
            self.assertTrue(np.isfinite(A).all())

    def test_redundant_history(self):
        s, z = fixture()
        for d in (s, z):
            d['x'][:, :, 2] = d['x'][:, -1:, 2]*np.linspace(0., 1., 18)
        one = features(s, z, 'endpoint')
        two = features(s, z, 'lag')
        np.testing.assert_array_equal(one, two)
        for mode in ('memory', 'band', 'rawlag'):
            self.assertTrue(np.isfinite(features(s, z, mode)).all())

    def test_baseline_replay(self):
        for layout in ('full', 'fixed', 'complement'):
            s, z = fixture(layout)
            orig = next(value for name, value in one_fit(s, z, 0, trace=True)
                        if name == 'stretch_point_wall')
            replay, _ = evaluate(s, z, 'endpoint', 'off', 'off', False)
            np.testing.assert_allclose(orig, replay, atol=1.e-7)


if __name__ == '__main__':
    unittest.main()
