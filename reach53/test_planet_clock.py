import unittest
import numpy as np
import torch
from .planet_clock import nominal
from .geometry import PRIMARY
from .source import INDEX
from .clocks import encode
from .pilot import build
from .kernel import predict


class TestClock(unittest.TestCase):
    def test_nominal(self):
        l=PRIMARY[1]
        n=40
        a=np.random.default_rng(931).normal(size=(n,75))
        mat=np.arange(11,dtype="d")[None].repeat(n,axis=0)
        v=encode(a,INDEX[l,0],mat,l,0)
        np.testing.assert_array_equal(v,nominal(v))
        mat[:,9]+=.08
        x=encode(a,INDEX[l,0],mat,l,0)
        prev=x.copy()
        out=nominal(x)
        np.testing.assert_array_equal(x,prev)
        np.testing.assert_array_equal(out,v)
        np.testing.assert_array_equal(nominal(torch.from_numpy(x)).numpy(),out)
        u=torch.from_numpy(x)
        self.assertTrue(torch.any(u[:,81]!=1.))
        torch.manual_seed(902)
        net=build("RelayPlain")
        with torch.no_grad():
            r=net(u)
            z=net(nominal(u))
            torch.testing.assert_close(z,net(u[:,:77]))
            torch.testing.assert_close(r[:,0],z[:,0]*u[:,81,None])
        mask=np.ones_like(a,dtype=bool)
        for k,t in predict(out,mask,False).items():
            np.testing.assert_array_equal(t,predict(x[:,:77],mask,False)[k])
            np.testing.assert_allclose(t[:,0]*x[:,81,None],predict(x,mask,False)[k][:,0],
                                       atol=1.e-6,rtol=1.e-6)
