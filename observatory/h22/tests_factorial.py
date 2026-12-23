import unittest
import numpy as np
import torch
from . import projected as P,factorial as F,bank as B

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(823)
    def test_recover(self):
        z=torch.randn(24,16,dtype=torch.float64)
        for flag in [False,True]:
            v=P.components(z,flag)
            torch.testing.assert_close(v.sum(1),z)
            r=z.reshape(-1,2,2,16)
            if flag:
                torch.testing.assert_close(v[:,0],r.flip((1,2)).reshape(-1,16))
                torch.testing.assert_close(v[:,1]+v[:,0],r.flip((2,)).reshape(-1,16))
                torch.testing.assert_close(v[:,2]+v[:,0],r.flip((1,)).reshape(-1,16))
            else:
                np.testing.assert_allclose(F.energy(z.numpy()),4*v.square().mean((0,2)).numpy()[[0,2,1,3]])
    def test_exact(self):
        z=torch.randn(24,16,dtype=torch.float64)
        np.testing.assert_allclose(P.walsh(z).numpy(),F.contrast(z.numpy()))
        self.assertAlmostEqual(F.energy(z.numpy()).sum(),float(z.square().mean()*4))
        np.testing.assert_allclose(F.performance(z.numpy(),z.numpy())['skill'],1.)
        np.testing.assert_allclose(F.performance(z.numpy(),-z.numpy())['skill'],-3.)
    def test_interaction(self):
        s=torch.randn(48,1,1,16)
        m=torch.randn(1,1,2,16)
        a=s.expand(-1,2,2,-1).clone()
        a[:,0]+=2.
        b=m.expand(48,2,2,16)
        for independent in [False,True]:
            q=P.components((a+b).reshape(-1,16),independent)
            self.assertLess(q[:,3].abs().max(),1.e-5)
        x=P.components((a*b).reshape(-1,16),True)
        self.assertGreater(x[:,3].abs().mean(),.01)
    def test_loss(self):
        z=torch.randn(32,75)
        y=torch.randn(32,517)
        y[:,-1]=1.
        for k in P.OPTIONS:
            m=P.Project("Twelve",[(z,y[:,:16])],k,48,8,2)
            e=P.objective(m,z,y,16)
            e.backward()
            self.assertTrue(torch.isfinite(e))
            torch.testing.assert_close(m(z[:8]),m(z)[:8],rtol=1.e-5,atol=1.e-6)
