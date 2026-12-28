import unittest
import torch
import numpy as np
from .transport import Transport, spatial_phase, propagate
from .frames import geometry
from .geometry import ACTIVE, UNSEEN, LONG, PAIRS
from .source import INDEX
from .diagnose import moments, explain


class TranslationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9411)

    def test_composition(self):
        plane=torch.randn(3,8,16,2,dtype=torch.float64)
        p=torch.from_numpy(geometry()["core"]).double()
        a,b=torch.randn(2,3,8,1,dtype=torch.float64)
        u,v=plane.unbind(-1)
        amp=torch.randn(3,8,3,16,2,dtype=torch.float64)
        goal=propagate(amp,spatial_phase(p,u,v,a))
        residual=spatial_phase(p,u,v,b)
        step=(b-a)*u
        moved=torch.view_as_real(torch.view_as_complex(amp)*torch.exp(1j*step[:,:,None,:]))
        check=propagate(moved,residual)
        torch.testing.assert_close(goal,check,atol=2.e-12,rtol=1.e-12)

    def test_input_restrictions(self):
        keys=[(l,0)for l in LONG+UNSEEN]+[(l,k)for l in ACTIVE for k in range(len(PAIRS))]
        packet=torch.randn(len(keys),77)
        packet[:,75]=torch.tensor([INDEX[p]for p in keys])
        packet[:,76]=.07
        mask=torch.rand(len(packet),75)>.2
        net=Transport(d=48).eval()
        with torch.no_grad():
            pred=net(packet,mask)
            packet[:,:75].neg_()
            packet[:,:75][~mask]=float('nan')
            again=net(packet,mask)
        torch.testing.assert_close(again,-pred)

    def test_amplitude_ceiling(self):
        y=np.random.default_rng(6).normal(size=(50,16))
        item=explain(moments(y,.5*y))
        np.testing.assert_allclose(item["oracle"],1.)
        np.testing.assert_allclose(item["slope"],2.)
        np.testing.assert_allclose(item["gain"],.75)
        np.testing.assert_allclose(item["rms"],.5)


if __name__=="__main__":
    unittest.main()
