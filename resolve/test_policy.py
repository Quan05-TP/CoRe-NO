import unittest

import numpy as np

from resolve import placement, policy as p


class PolicyTest(unittest.TestCase):
    def test_kriging_ratio(self):
        r = p.plan()
        np.testing.assert_array_equal(r[:, 0], 1.)
        dst = placement._coords(placement.PATCH, [1, 2])
        for j in (0, 19, 34, 43):
            v, e, _ = p._laws()[j]
            for idx in (0, 145, 4266, 4275):
                obs = p._obs(idx)
                k = v[placement._index(obs, obs)]+e*np.eye(75)
                c = v[placement._index(obs, dst)]
                _, risk = placement._base(k, c, e, k[0, 15])
                if not idx:
                    base = risk
                np.testing.assert_allclose(r[j, idx], risk/base, rtol=1.e-8)

    def test_no_lookahead(self):
        x = np.random.default_rng(42).normal(size=(5, 5, 20, 20))
        xy = p.sites(4266)
        np.testing.assert_array_equal(xy[:3], p.sites(0)[:3])
        self.assertEqual((xy != p.sites(0)).any(2).sum(), 2)
        first = x[:, :3, p.panel.MASK]
        r = np.ones((44, 4276, 2))
        r[:, 4266] = .95
        np.testing.assert_array_equal(p.choose(first, r), [4266]*5)
        with self.assertRaises(ValueError):
            p.choose(x[:, :, p.panel.MASK], r)
        z = np.full_like(x, np.nan)
        idx = (slice(None), np.arange(5)[:, None], xy[:, :, 0], xy[:, :, 1])
        z[idx] = x[idx]
        np.testing.assert_array_equal(p.forecast(x, 4266), p.forecast(z, 4266))
        np.testing.assert_allclose(p.forecast(x, 0), placement.predict(x, p.panel.MASK), atol=1.e-6)
