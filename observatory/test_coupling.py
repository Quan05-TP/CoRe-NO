import unittest
import torch
from . import modes, coupling, inputs


class TestTransfer(unittest.TestCase):
    def test_matrix(self):
        torch.manual_seed(11)
        x = torch.randn(3,8,5,5,2,dtype=torch.float64)
        p = .35*torch.randn(3,8,5,2,dtype=x.dtype)
        b = coupling.transition(x,p,False)
        a = coupling.transition(x,p,True)
        z = x.flatten(-2)
        torch.testing.assert_close(z@b, modes._complex_mul(x,p.unsqueeze(-3)).flatten(-2))
        v = z[:,:,:-1]
        gamma = .05+.25*v.square().sum((-2,-1),keepdim=True)
        u = torch.linalg.solve(v.mT@v+gamma*torch.eye(10), v.mT @ (z[:,:,1:]-v@b))
        u = u*(1-torch.eye(5).repeat_interleave(2,0).repeat_interleave(2,1))
        torch.testing.assert_close(a-b,u/(1+4*torch.linalg.matrix_norm(u,keepdim=True)))
        self.assertLess(float(torch.linalg.matrix_norm(a-b).max()),.25)

    def test_match_controls(self):
        torch.manual_seed(29)
        m = modes.ModalOperator().double()
        x = torch.randn(3,5,15,dtype=torch.float64)
        xy = torch.tensor(inputs.panel.MASK).nonzero()
        prior = torch.randn(3,2,100,dtype=x.dtype)
        ref = m(x,xy,prior)[0]
        for enable in (False,True):
            control = coupling.Mixed(enable).double()
            control.load_state_dict(m.state_dict())
            y,s = control(x,xy,prior)
            if not enable:
                torch.testing.assert_close(y,ref)
                torch.testing.assert_close(s,m.diagnostics(x,xy,prior)["motion_scale"])
            else:
                self.assertGreater(float((y-ref).abs().max()),1.e-6)
            y.square().mean().backward()
            for p in control.parameters():
                self.assertTrue(p.grad.isfinite().all())

    def test_zero(self):
        self.assertEqual(len(set(coupling.cases())),96)
        xy = torch.tensor(inputs.panel.MASK).nonzero()
        z = torch.ones(3,5,15)
        p = torch.ones(3,2,100)
        m = coupling.Mixed(True)
        y,_ = m(z,xy,p)
        torch.testing.assert_close(y,p)
        y.mean().backward()
        for t in m.parameters():
            self.assertTrue(t.grad.isfinite().all())
