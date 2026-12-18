import unittest
import torch
import numpy as np
from . import bank, signed, base
from evolve import panel


class SignedTest(unittest.TestCase):
    def test_start_and_gradient(self):
        torch.manual_seed(42)
        x = torch.randn(6,5,20,20)
        x = x[:,0:1]+.12*x
        for arm in signed.NAMES:
            m = signed.build(arm,panel.MASK)
            y = m(x)
            np.testing.assert_allclose(y.detach().numpy(),bank.predict(x.numpy())[0],atol=1.e-5)
            base.loss(y,torch.randn_like(y)).backward()
            self.assertGreater(float(m.f[-1].weight.grad.norm()),0.)
            self.assertTrue(all(p.grad is None for p in m.fixed.parameters()))

    def test_sign_mask_and_independence(self):
        torch.manual_seed(512)
        model = signed.build("Signed",panel.MASK)
        torch.nn.init.normal_(model.f[-1].weight)
        x = torch.randn(8,5,20,20)
        x = x[:,0:1]+.08*x
        y = model(x)
        x[:,:,~panel.MASK] = float("nan")
        torch.testing.assert_close(model(-x[:1]),-y[:1])
