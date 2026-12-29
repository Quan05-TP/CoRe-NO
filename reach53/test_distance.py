"""Independent finite-vector checks of the table-level diagnostics."""
import unittest
import numpy as np
from . import distance
from .metrics import align,decompose,parts,COMPONENTS,MOMENTS


class Energy(unittest.TestCase):
    def test_oracle(self):
        rng=np.random.default_rng(92051)
        y=rng.standard_normal((231,16))
        a,b=parts(y)[1:]
        for pred in (rng.standard_normal(y.shape),-.24*y+3,np.zeros_like(y),1.+.7*y+rng.standard_normal(y.shape)):
            m=decompose(y,pred).sum(0)
            rows={}
            for band,totals in zip(COMPONENTS,m):
                rows[band]=dict(zip(MOMENTS,totals))
                rows[band].update(align(totals))
            result=distance.split(rows)
            z=parts(pred)[1:]
            probes=(np.r_[z[0].ravel(),np.zeros_like(b).ravel()],
                    np.r_[np.zeros_like(a).ravel(),z[1].ravel()])
            design=np.stack(probes,axis=1)
            t=np.r_[a.ravel(),b.ravel()]
            for c,col in ((design,"split_limit"),(design.sum(1,keepdims=True),"scalar_limit")):
                g=np.linalg.lstsq(c,t,rcond=None)[0]
                self.assertAlmostEqual(result[col],np.sum((t-c@g)**2)/np.sum(t*t),places=11)
            self.assertAlmostEqual(result["raw"],np.sum((t-design.sum(1))**2)/np.sum(t*t),places=11)

    def test_bad_moments(self):
        with self.assertRaises(AssertionError):
            distance.terms(dict(target2=1.,fit2=1.,inner=1.2,reduction=1.4,corrected=1.44))
