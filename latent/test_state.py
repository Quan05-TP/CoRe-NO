import unittest
import torch
import numpy as np

from evolve import dispersion, panel
from phase import spectrum
from . import fit, base, state


class StateTests(unittest.TestCase):
    def test_conditional_covariance(self):
        xy = np.argwhere(panel.MASK)
        patch = np.indices((10,10)).reshape(2,-1).T + 5
        src = np.column_stack((np.tile(xy,(5,1)),np.repeat(np.arange(-4,1),15)))
        dst = np.column_stack((np.tile(patch,(2,1)),np.repeat([1,2],100)))
        checks, values = state.maps()
        for j, law in enumerate(list(dispersion.LAWS[:4])+spectrum._laws()):
            kernel = dispersion._cov if j < 4 else spectrum._cov
            k = kernel(src,src,law) + law[-1]*np.eye(75)
            c = kernel(src,dst,law)
            w = np.linalg.solve(np.block([[k,np.ones((75,1))],
                                          [np.ones((1,75)),np.zeros((1,1))]]),
                                np.vstack([c,np.ones(200)]))[:75]
            v = kernel(dst,dst,law) - w.T@c - c.T@w + w.T@k@w
            v1 = v[:100,:100]+v[100:,100:]
            v2 = v[100:,:100]+v[:100,100:]
            np.testing.assert_allclose(values[j,0],np.diag(v1+v2)*.25,atol=1.e-8)
            np.testing.assert_allclose(values[j,1],np.diag(v1-v2),atol=1.e-8)
            self.assertFalse(checks[j,45:,:15].any())
            self.assertFalse(checks[j,60:,15:].any())
            np.testing.assert_allclose(checks[j].sum(0),1.,atol=1.e-8)

    def test_prior_and_gradients(self):
        torch.manual_seed(77)
        x = torch.randn(5,5,20,20)
        y = torch.randn(5,2,100)
        expected = spectrum.predict(x.numpy())[0]
        for arm in fit.ARMS:
            m = fit.build(arm,panel.MASK)
            result = m(x)
            np.testing.assert_allclose(result.detach().numpy(),expected,atol=1.e-5)
            base.loss(result,y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in m.parameters()))

    def test_no_hidden_inputs_and_signed_symmetry(self):
        torch.manual_seed(215)
        x = torch.randn(4,5,20,20)
        model = state.Filter("Filter")
        torch.nn.init.normal_(model.encoder[-1].weight)
        a,v = model.estimate(x)
        self.assertTrue((v>0.).all())
        x[:,:,~panel.MASK] = float("nan")
        b,w = model.estimate(-x)
        torch.testing.assert_close(b,-a)
        torch.testing.assert_close(v,w)
        torch.testing.assert_close(model(x[:1]),a[:1],rtol=1.e-4,atol=1.e-5)
