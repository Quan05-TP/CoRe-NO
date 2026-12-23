import unittest
import torch,numpy as np
from . import exchange as X,bank as B

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(300)
    def test_swap(self):
        z=torch.arange(4*3*9).view(12,9)
        torch.testing.assert_close(X.source(z),X.other(z,1))
        torch.testing.assert_close(X.medium(z),X.other(z,2))
        torch.testing.assert_close(X.medium(X.source(z)),X.other(z,3))
    def test_factor(self):
        m=X.Propagator(32,8,"Full")
        a=torch.randn(4,8,64)
        q=torch.randn(4,8,80)
        y=m.scatter(a,q)
        self.assertEqual(y.shape,a.shape)
        m.action="nolaw"
        torch.testing.assert_close(m.scatter(a,q),a)
        m.action=None
        q[...,48:]=0
        torch.testing.assert_close(m.scatter(a,q).square().sum(-1),a.square().sum(-1),rtol=1.e-5,atol=1.e-5)
    def test_no_leakage(self):
        for mode in B.MODES:
            fit=[(torch.randn(128,75),torch.randn(128,16))]
            m=X.Exchange(mode,fit,"Full",64,8,2)
            z=torch.randn(12,75,requires_grad=True)
            p=m(z)
            self.assertEqual(p.shape,(12,16))
            u=m.fields(z,8)
            torch.testing.assert_close(u[:12,m.central],p)
            p[0].sum().backward()
            self.assertFalse(z.grad[1:].any())
            z.grad.zero_()
            u[-8,m.central].sum().backward()
            self.assertEqual(torch.nonzero(z.grad.norm(dim=1)).flatten().tolist(),[5,6])
            y=torch.randn(12,517)
            y[:,-1]=1.
            value=X.risk(m,z,y,8)
            value.backward()
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters()))
    def test_level(self):
        from . import crossheat
        pars,flag=crossheat.parameters(733)
        np.testing.assert_array_equal(pars[:2,:2],pars[2:,:2])
        np.testing.assert_array_equal(pars[::2,2:],pars[1::2,2:])
        u=crossheat.prepare(pars,80,48,1./30.,1.18)
        torch.testing.assert_close(u.drive[::2],u.drive[1::2])
        torch.testing.assert_close(u.half[:2],u.half[2:])
        self.assertGreater((u.drive[0]-u.drive[2]).abs().max().item(),0.)
        self.assertGreater((u.half[0]-u.half[1]).abs().max().item(),0.)
    def test_slab(self):
        from . import crossslab
        box,f=crossslab.start(8163,20,.05)
        torch.testing.assert_close(box.state[::2],box.state[1::2])
        torch.testing.assert_close(box.damp[:2],box.damp[2:])
        box.step()
        self.assertLess(box.residuals()["wall"],1.e-5)
        self.assertLess(box.residuals()["div"],1.e-4)
        self.assertGreater((box.state[0]-box.state[1]).abs().max().item(),0.)
