"""Independent dual/primal equivalence and paired aggregation checks."""
import unittest
from .test_geometry_response import synthetic
from .geometry_response_run import np, op, score, same_prior
from .geometry_response_report import paired


class GeometryControls(unittest.TestCase):
    def test_same_prior_is_dual_kernel_ridge(self):
        for kind in ('smooth', 'gap'):
            for layout in ('full','fixed','complement'):
                s,z = synthetic(kind,layout)
                primal, _ = op.evaluate(s,z,pool=False)
                dual, _ = same_prior(s,z,select=False)
                np.testing.assert_allclose(primal,dual,atol=1.e-6,rtol=1.e-6)

    def test_no_targets_and_reference_selection(self):
        s,z = synthetic('smooth','complement')
        with self.assertRaises(ValueError):
            same_prior(s,dict(z,y=None))
        for linear in (False,True):
            out,info = same_prior(s,z,linear=linear)
            perm = np.arange(len(s['y']))[::-1]
            v={k:w[perm] for k,w in s.items()}
            alt,diag = same_prior(v,z,linear=linear)
            self.assertEqual(info['ridge'],diag['ridge'])
            np.testing.assert_allclose(out,alt,atol=1.e-6)

    def test_aggregation_and_pairing(self):
        x = np.random.default_rng(548).uniform(.5,3.,size=(16,154))
        table = paired(x,2.*x)
        self.assertAlmostEqual(table['gain_pct'],50.)
        self.assertAlmostEqual(table['hi'],50.)
        self.assertAlmostEqual(table['lo'],50.)
        self.assertEqual(table['panel_wins'],16)
        self.assertEqual(table['object_wins'],154)
        y = np.arange(36.).reshape(3,4,3)
        row = score(y,np.zeros_like(y),np.ones(3))
        loss = np.mean(np.square(row['groups']))
        mse = np.mean(np.add(row['template_mse'],row['variation_mse']))
        self.assertAlmostEqual(loss,mse)


if __name__=='__main__':
    unittest.main()
