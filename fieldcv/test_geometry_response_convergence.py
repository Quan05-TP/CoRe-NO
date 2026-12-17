"""Exercise solver replay independently of the original prediction routines."""
import unittest
from .test_geometry_response import synthetic
from .geometry_response_convergence import fit, np, op, TOL, MAX_ITER


class ConvergenceTest(unittest.TestCase):
    def test_reproduce_reference_arms(self):
        for geometry in ('smooth','gap'):
            for layout in ('full','fixed','complement'):
                s,z = synthetic(geometry,layout)
                for steps in (0,8):
                    replay, logs = fit(s,z,steps)
                    original,_ = op.evaluate(s,z,pool=bool(steps))
                    np.testing.assert_allclose(replay,original,rtol=1.e-10,atol=1.e-10)
                    self.assertTrue(all(r['iteration']==steps for r in logs))

    def test_stop_uses_support_only(self):
        s,z = synthetic('smooth','complement')
        out, logs = fit(s,z)
        _, other = fit(s,dict(z,x=z['x']*2.))
        self.assertEqual(logs,other)
        self.assertTrue(np.isfinite(out).all())
        for r in logs:
            self.assertGreaterEqual(r['iteration'],8)
            self.assertTrue(r['relative_change']<TOL or r['iteration']==MAX_ITER)


if __name__ == '__main__':
    unittest.main()
