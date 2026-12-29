import unittest
import numpy as np
from . import revisit as r
from .reduce import per_unit,CHECKS
from .metrics import loss


class Tests(unittest.TestCase):
    def test_reduction(self):
        rng=np.random.default_rng(55314)
        y=rng.normal(size=(30,16))
        ids=rng.integers(3,size=30)
        x=rng.normal(size=(len(r.p.CELLS),30,16))
        old=r.p.groups()
        old.update(d4=[k for k in r.MAIN if r.p.CELLS[k][0].gap==4],
                   d8=[k for k in r.MAIN if r.p.CELLS[k][0].gap==8])
        expected=per_unit(loss(x-y),ids,old,3,np.ones(30))[[CHECKS.index(k)for k in r.ENDPOINTS]]
        np.testing.assert_allclose(expected,r.reduce_y(y,ids,x[list(r.MAIN)],3))

    def test_complete(self):
        a,b={},{}
        for k in r.p.NAMES:
            n=r.SIZES[k]
            a[k]=np.ones((8,len(r.METHODS),4,n,3))
            b[k]=np.ones((4,n,3))
            a[k][:,r.METHODS.index(r.NOMINEE)]*=.75
        q,z=r.describe(a,b,"time",r.design(reps=24))
        self.assertEqual(len(q),70*4*7)
        for w in z:
            if w["method"]==r.NOMINEE:
                self.assertAlmostEqual(w["lo_pc"],25.)
                self.assertEqual(w["wins"],8)
        self.assertEqual(len(set(r.NEW)),22)
