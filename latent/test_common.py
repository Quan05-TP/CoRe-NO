import unittest
import torch
import numpy as np
from . import common, base, bank
from evolve import panel


class CommonTests(unittest.TestCase):
    def test_shared_prior(self):
        torch.manual_seed(54)
        x = torch.randn(5,5,20,20)
        y,v,_ = bank.predict(x.numpy())
        for arm in common.NAMES+common.CONTROLS:
            model = common.Observer(arm)
            out,var = model.estimate(x)
            np.testing.assert_allclose(out.detach().numpy(),y,atol=1.e-5)
            np.testing.assert_allclose(var.detach().numpy(),v,rtol=1.e-5)
            base.loss(out,torch.randn_like(out)).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_inductive_and_masked(self):
        model = common.Observer("Observer")
        torch.nn.init.normal_(model.f[-1].weight)
        x = torch.randn(5,5,20,20)
        y,v = model.estimate(x)
        x[:,:,~panel.MASK] = float("nan")
        a,b = model.estimate(-x[:1])
        torch.testing.assert_close(y[:1],-a)
        torch.testing.assert_close(v[:1],b)
