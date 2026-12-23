import unittest
import numpy as np
from . import panels as P

class TestPanels(unittest.TestCase):
    def test_alignment(self):
        u=[]
        for k,(g,m)in zip(P.NAMES[:4],P.SHAPE[:4]):
            u.extend((k,i)for i in range(g)for j in range(m))
        v=[("Damped",j%120)for j in range(1200)]
        t=[(k,0)for k in ("rb12","rb20")for _ in range(33)]
        a=P.align_order([u,v,t])
        ids=np.concatenate([np.arange(n)[q]for n,q in zip(P.E.N,[P.old.order(),P.damped.order(),
                P.paired.order()])])[P.E.permutation()]
        first=0
        for k in P.NAMES[:4]:
            length=a[k].size
            np.testing.assert_array_equal(ids[a[k].ravel()],first+np.arange(length))
            first+=length
        np.testing.assert_array_equal(ids[a["Damped"]],np.arange(1200).reshape(10,120).T)
        for i,k in enumerate(P.EXTRA[:2]):
            np.testing.assert_array_equal(ids[a[k].ravel()],np.arange(33)+i*33)
    def test_targets(self):
        x=np.arange(6*100).reshape(6,10,10)
        y=P.aligned(x)
        np.testing.assert_array_equal(y[0,P.CENTER],x[5,3:7,3:7].ravel())
        np.testing.assert_array_equal(y[0,100:200],x[2].ravel())
        self.assertRaises(ValueError,P.aligned,x[1:])
