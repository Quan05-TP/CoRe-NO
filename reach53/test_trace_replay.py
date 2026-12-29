import unittest
import numpy as np
from . import trace_replay as r
from .geometry import LONG


class TestReplay(unittest.TestCase):
    def test_original(self):
        a,v=r.mapping(r.CROSS)
        ids,sites=r.trace._sites("Cross")
        np.testing.assert_array_equal(a,ids)
        self.assertEqual(v,sites)
        data=np.random.default_rng(420).normal(size=(167,84)).astype("f")
        data[1]=0.
        data[2]=1.e-6
        data[:,81]=1.
        x=data[:,:75]
        z=x-x.mean(1,keepdims=True)
        s=(z*z).mean(1,keepdims=True).clip(1.e-16)**.5
        for stable in [False,True]:
            y,n=r.predict(data,r.CROSS,stable)
            z1=z/s
            ref=np.concatenate([r.trace.predict(z1[i:i+144],"Cross",stable,0).astype("f")
                                for i in range(0,len(z1),144)])*s
            np.testing.assert_array_equal(y,ref)
            self.assertEqual(n,0 if stable else 4)

    def test_adaptation(self):
        x=np.random.default_rng(123).normal(size=(15,84)).astype("f")
        x[:,81]=1.
        slow=x.copy()
        slow[:,81]=.75
        for a,b in zip(r.PRIMARY[::2],r.PRIMARY[1::2]):
            self.assertEqual((a.step,b.step),(1,2))
            for stable in (False,True):
                y,n=r.predict(x,a,stable)
                y2,n2=r.predict(slow,b,stable)
                np.testing.assert_allclose(y*.375,y2,rtol=2.e-6,atol=1.e-8)
                self.assertEqual(n+n2,0)
                z=x.copy()
                z[:,:75]*=-1
                np.testing.assert_allclose(-y,r.predict(z,a,stable)[0],atol=1.e-7)
        with self.assertRaises(ValueError):r.mapping(LONG[0])
        self.assertEqual(len(r.CELLS),13)
