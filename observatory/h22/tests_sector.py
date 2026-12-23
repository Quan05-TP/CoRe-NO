import torch,unittest
from . import sector as L,bank as B
from ..h15.source import norm
class TestSector(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2498)
    def test_sector_kernel(self):
        logits=torch.randn(11,4)
        w=L.split_channel(logits)
        torch.testing.assert_close(w.square().sum(1),torch.ones(11))
        h=torch.randn(11,3,4)
        lift=(w[:,:,None,None]*h[:,None]).flatten(1)
        gram=h.flatten(1)@h.flatten(1).T
        torch.testing.assert_close(lift@lift.T,gram*(w@w.T))
        self.assertTrue((w@w.T<=1.00001).all())
    def test_identical_exteriors(self):
        x=torch.randn(32,75)
        y=torch.randn(32,16)
        m=L.Model("Twelve",[(x,y),(x,2.*y)],h=64,k=8,depth=2)
        for s in L.likelihood_score(norm(x)[0],m):
            torch.testing.assert_close(s[:,0],s[:,1])
    def test_models(self):
        x=torch.randn(32,75)
        y=torch.randn(32,516)
        z,_=norm(x)
        for mode in B.MODES:
            for kind in ("Sector","ClockShare","BareSector"):
                m=L.Model(mode,[(x,y[:,:16])],kind,h=48,k=8,depth=2)
                q=m(z)
                torch.testing.assert_close(q[8:9],m(z[8:9]),atol=3.e-6,rtol=3.e-5)
                v=L.objective(m,z,y,16)
                v.backward()
                self.assertFalse(any(p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()))
