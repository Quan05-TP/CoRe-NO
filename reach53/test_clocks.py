import unittest
import numpy as np
import torch
from .geometry import TEST, ACTIVE
from .source import INDEX
from .clocks import offsets, encode
from .pilot import build


class RealClock(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_time_only(self):
        rng=np.random.default_rng(538)
        times=np.cumsum(1.+.03*rng.normal(size=(8,11)),axis=1)
        for l in TEST:
            for lag in range(3):
                t,r=offsets(times,l,lag)
                h=times[:,10+np.array(l.times(lag))]
                u=np.diff(h,axis=1)/l.step/t[:,None]
                np.testing.assert_allclose(r[:,5-l.frames:4],u)
                np.testing.assert_allclose(r[:,4+lag]*t,times[:,10]-times[:,9])
                self.assertTrue(np.all(r[:,5+lag:]==1.))
        times[0,1]=times[0,0]
        with self.assertRaises(ValueError):offsets(times,TEST[0],1)

    @torch.no_grad()
    def test_regular_clock(self):
        values=np.random.default_rng(53).normal(size=(2,75))
        times=np.tile(.3*np.arange(11),(2,1))
        records=np.vstack([encode(values,INDEX[l,0],times,l,i)
                          for l in (TEST[0],TEST[3],TEST[-2])for i in (0,1,2)])
        x=torch.tensor(records)
        for k in ("SingleHead","Transport","SHRED","Senseiver","MaskedFNO","FLRONet"):
            net=build(k).eval()
            p=net(x[:,:77])
            r=net(x)
            torch.testing.assert_close(p,r,rtol=1.e-5,atol=1.e-6)
            # Future readings never enter a forecast. A changed query
            # horizon may affect that horizon and those following it.
            alt=x.clone()
            alt[:,-1]=1.03
            torch.testing.assert_close(net(alt)[:,:2],r[:,:2])


if __name__=="__main__":
    unittest.main()
