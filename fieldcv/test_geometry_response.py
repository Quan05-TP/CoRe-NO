"""Synthetic checks independent of all development and held-out field data."""
import unittest
from .hxldc_center import np, panel, reference
from .geometry_response import (evaluate, predict, gap_evidence, memory_basis,
                                response_fit, head_mode, coordinates)


def synthetic(geometry='smooth', layout='full'):
    rng = np.random.default_rng(7794)
    q = np.array([(a, b) for a in (.09, .23, .74, .81, .92)
                  for b in (.11, .24, .36, .48, .71, .83)])
    if geometry == 'smooth':
        t = np.linspace(-.42, .42, 21)
        target = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
    else:
        a = rng.uniform(-.44, .44, (600, 2))
        t = rng.uniform(-.42, .42, 64)
        target = np.vstack([a[(a[:, 0]<.16)|(a[:, 0]>.24)],
                            np.column_stack([.16+0.*t, t]), np.column_stack([.24+0.*t, t])])
    x = rng.uniform(size=(20, 36, 4))
    x[:, :, 0] = np.linspace(0., 1., x.shape[1])
    x[:, :, 1] = 0.
    x[:, :, 3] = x[:, :1, 3]
    level = np.linspace(1., 2., 16)[:, None]
    radius = np.linalg.norm(q-.5, axis=1)[None]
    u = np.sin(q[None, :, 0]*3.+.4)
    v = np.sin((q[None, :, 1]-.5)*5.)
    if geometry == 'smooth':
        fields = [level*radius, level**2*(1.+radius**2), level*(.1+radius**2),
                  level**2*(1.-.1*radius**2), np.ones_like(level*radius)]
    else:
        fields = [level*u, level*v, level**2*(3.-u**2-v**2)]
    y = np.stack(fields, 2)
    s = reference(dict(panel(x[:16], q), y=y), 50433, layout)
    z = panel(x[16:], .5+.5*target)
    return s, z


class GeometryTest(unittest.TestCase):
    def test_gap_cloud_and_counterexample(self):
        _, z = synthetic('gap')
        q = z['q'][0]
        g = gap_evidence(q)
        self.assertEqual(g['axis'], 0)
        self.assertAlmostEqual(g['left'], .16, places=6)
        self.assertIsNone(gap_evidence(synthetic()[1]['q'][0]))
        sub = q[np.random.default_rng(705).permutation(len(q))[:int(.75*len(q))]]
        self.assertAlmostEqual(gap_evidence(sub)['right'], .24, places=6)
        # A missing coordinate strip in a smooth fluid and a physical wall
        # can induce the exact same input point cloud.
        censored = np.vstack([q, .5+.5*np.array([[.20, .0], [.21, .02]])])
        left = .5+.5*.16
        right = .5+.5*.24
        visible = censored[(censored[:, 0] <= left) | (censored[:, 0] >= right)]
        self.assertEqual(gap_evidence(visible), g)
        self.assertAlmostEqual(np.linalg.norm(coordinates(q, g)), np.linalg.norm(2*q-1))

    def test_conditional_coupling(self):
        rng = np.random.default_rng(710)
        a = rng.uniform(-.8, .8, (80, 2))
        geo = dict(left=.1, right=.2, extent=.4)
        v = rng.uniform(size=(len(a), 2))
        p = np.sum(v*v, 1)
        raw, log = head_mode(a, a, v[None], p[None], geo, check=(v, p))
        self.assertIsNone(raw)
        self.assertEqual(log['reason'], 'weak_anticorrelation')
        raw, log = head_mode(a, a, v[None], -p[None], geo, check=(v, -p))
        self.assertTrue(log['accepted'])
        self.assertTrue(np.isfinite(raw).all())
        raw, log = head_mode(a[a[:, 0]<0], a, v[None], p[None], geo)
        self.assertEqual(log['reason'], 'sparse')

    def test_channel_order_and_dimensions(self):
        for geometry in ('smooth', 'gap'):
            for layout in ('full', 'fixed', 'complement'):
                s, z = synthetic(geometry, layout)
                out, info = evaluate(s, z)
                perm = np.arange(out.shape[2])[::-1]
                other = predict(dict(s, y=s['y'][..., perm]), z)
                np.testing.assert_allclose(out[..., perm], other, atol=1.e-6, rtol=1.e-6)
                if geometry == 'gap' and layout == 'full':
                    self.assertTrue(any(v['accepted'] for v in info['coupling'].values()))
                if geometry == 'smooth':
                    self.assertTrue(info['amplitude'][0])
                self.assertTrue(np.isfinite(predict(dict(s, y=s['y'][..., :1]), z)).all())

    def test_reject_labels(self):
        s, z = synthetic()
        for alt in (dict(y=None), dict(ay=None), dict(sx=np.ones((4, 1, 2))),
                    dict(sy=np.ones((4, 1, 3)))):
            with self.assertRaises(ValueError):
                predict(s, dict(z, **alt))

    def test_order_and_batch(self):
        for kind in ('smooth', 'gap'):
            s, z = synthetic(kind, 'complement')
            x = predict(s, z)
            first = {k: v[:1] for k, v in z.items()}
            np.testing.assert_allclose(x[:1], predict(s, first), atol=1.e-7)
            perm = np.random.default_rng(5).permutation(x.shape[1])
            reordered = dict(z, q=z['q'][:, perm], w=z['w'][:, perm])
            np.testing.assert_allclose(x[:, perm], predict(s, reordered), atol=1.e-7)
            other = {k: v[::-1] for k, v in s.items()}
            np.testing.assert_allclose(x, predict(other, z), atol=1.e-6)

    def test_redundancy_and_missing_observations(self):
        s, z = synthetic('smooth')
        for d in (s, z):
            d['x'][:, :, 2] = d['x'][:, -1:, 2]*np.linspace(0., 1., 36)
        A, B, info = memory_basis(s, z)
        self.assertEqual(info['dynamic'], 0)
        E, F, _ = memory_basis(s, z, memory=False)
        np.testing.assert_allclose(A, E)
        np.testing.assert_allclose(B, F)
        t = dict(s, q=s['q'].copy())
        t['q'][:, 0] = t['q'][:, 1]
        with self.assertRaises(ValueError):
            response_fit(t, z)


if __name__ == '__main__':
    unittest.main()
