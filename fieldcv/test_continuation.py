"""Synthetic numerical checks for spatial continuation and fixed-design PRESS."""
import unittest

import numpy as np

from . import continuation as cont
from . import external


def fixture(aligned=False):
    rng = np.random.default_rng(217)
    x = rng.normal(size=(9, 8, 8))
    x[..., :2] = rng.random((9, 8, 2))
    q = rng.random((9, 5, 2))
    if aligned:
        q[:] = q[0]
    w = rng.uniform(.1, 1., q.shape[:2])
    if not aligned:
        w[::2, -1] = 0.
    arrays = dict(x=x, xm=np.ones(x.shape[:2], bool), q=q, w=w / w.sum(1, keepdims=True),
                  sy=rng.normal(size=(9, 4, 1)), sx=rng.random((9, 4, 2)))
    s = {k: v[:6].copy() for k, v in arrays.items()}
    z = {k: v[6:].copy() for k, v in arrays.items()}
    s['y'] = rng.normal(size=(6, 5, 2))
    return s, z


class ContinuationTest(unittest.TestCase):
    def test_spatial_press_matches_individual_refits(self):
        rng = np.random.default_rng(381)
        r = rng.random((8, 2))
        r[-1] = r[0]  # a repeated location still has an observation nugget
        y = rng.normal(size=(len(r), 3))
        for spec in cont.space_bank():
            with self.subTest(spec=spec):
                mean, var = cont.kriging(r, r, y, spec, omit=True)
                for j in range(len(r)):
                    keep = np.arange(len(r)) != j
                    mu, v = cont.kriging(r[keep], r[j:j+1], y[keep], spec)
                    np.testing.assert_allclose(mean[j], mu[0], atol=1.e-10)
                    np.testing.assert_allclose(var[j], v[0], atol=1.e-10)
                self.assertTrue((var >= 0).all())

    def test_block_press_matches_fixed_design_ridge(self):
        s, z = fixture()
        state = cont.fit_reference(s, z, 2)
        pred, query = external.local_ridge(s, z, state, 2)
        # Hold the descriptor basis and penalty fixed. Remove all responses
        # from a reference object, not just the point being predicted.
        A, B = external.bases(external.local_features(s, state['q'], 2),
                              external.local_features(z, z['q'], 2))
        n, _, d = A.shape
        for k, lam in enumerate((.0002, .01, .25)):
            penalty = np.eye(d) * (n * lam)
            penalty[0, 0] = 0.
            for j in range(n + 1):
                keep = np.arange(n) != j
                X = A[keep].reshape(-1, d)
                Y = state['truth'][keep].reshape(len(X), -1)
                w = state['w'][keep].reshape(-1, 1)
                coef = np.linalg.solve(X.T @ (w * X) + penalty, X.T @ (w * Y))
                if j < n:
                    # Nearly interpolating folds amplify roundoff in both the
                    # ridge inverse and the solve with I-H on the held block.
                    tol = 1.e-6 if lam < .001 else 1.e-9
                    np.testing.assert_allclose(pred[k, j], A[j] @ coef, atol=tol)
                else:
                    np.testing.assert_allclose(query[k], B @ coef, atol=2.e-8)

    def test_aligned_press_excludes_object_and_site(self):
        s, z = fixture(aligned=True)
        state = cont.fit_reference(s, z, 0)
        self.assertTrue(state['aligned'])
        ref = cont.matrices(s, state, state['q'], True)[0]
        # Perturb an entire object and a common site without changing the
        # fixed normalization. Neither can influence the intersection.
        state['y'][1] += 13.
        state['y'][:, 2] -= 23.
        other = cont.matrices(s, state, state['q'], True)[0]
        np.testing.assert_allclose(ref[:, :, 1, 2], other[:, :, 1, 2], atol=1.e-10)
        self.assertGreater(np.max(np.abs(ref - other)), 1.e-3)

    def test_padding_and_unrevealed_sensor_values_are_ignored(self):
        s, z = fixture()
        def predictions():
            return {name: y for name, y, _, _ in cont.evaluate(s, z, sites=2)}
        for d in (s,z):
            d['xm'][:,-1] = False
        expected = predictions()
        for d in (s, z):
            d['x'][:,-1] = np.nan
            d['sy'][:, 1::2] = np.nan
            d['sx'][:, 1::2] = np.nan
        s['y'][s['w'] == 0] = np.nan
        s['q'][s['w'] == 0] = np.nan
        for arm, actual in predictions().items():
            with self.subTest(arm=arm):
                self.assertTrue(np.isfinite(actual).all())
                np.testing.assert_allclose(actual, expected[arm], atol=1.e-10)

    def test_constant_fields_both_layouts(self):
        for aligned in (True, False):
            s, z = fixture(aligned)
            s['y'][:] = [4., -7.]
            for arm, y, _, _ in cont.evaluate(s, z, sites=0):
                with self.subTest(aligned=aligned, arm=arm):
                    np.testing.assert_allclose(y, np.broadcast_to([4., -7.], y.shape))
            with self.assertRaises(ValueError):
                cont.fit_reference(s, dict(z, y=s['y'][:len(z['x'])]), 0)


if __name__ == '__main__':
    unittest.main()
