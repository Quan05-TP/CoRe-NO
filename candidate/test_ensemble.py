"""CPU checks for the common prior, observation isolation and energy loss."""
import unittest

import numpy as np
import torch

from evolve import panel
from latent import bank
from . import ensemble


class EnsembleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(25)
        cls.x = torch.randn((5,5,20,20),generator=rng)
        cls.y = torch.randn((5,2,100),generator=rng)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_start_and_gradients(self):
        expected = bank.predict(self.x.numpy())[0]
        for arm in ensemble.ARMS:
            model = ensemble.build(arm,panel.MASK)
            k = 1 if arm == "Point" else 8
            paths,w = model.distribution(self.x)
            self.assertEqual(paths.shape,(len(self.x),k,2,100))
            torch.testing.assert_close(w.sum(1),torch.ones(len(self.x)))
            mean = (paths*w[:,:,None,None]).sum(1)
            np.testing.assert_allclose(mean.detach().numpy(),expected,atol=1.e-6)
            torch.testing.assert_close(model(self.x),mean)
            if k > 1:
                self.assertGreater(float(paths.std(1).mean()),0.)
            objective = ensemble.loss(model,self.x,self.y)
            objective.backward()
            for name,p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad,name)
                    self.assertTrue(p.grad.isfinite().all(),name)
            if k > 1:
                self.assertGreater(model.mode.weight.grad.abs().sum().item(),0.)
                self.assertGreater(model.gate[-1].weight.grad.abs().sum().item(),0.)

    @torch.no_grad()
    def test_information_and_symmetry(self):
        model = ensemble.build("Branch",panel.MASK)
        model.gate[-1].weight.uniform_(-.1,.1)
        model.update.weight.uniform_(-.1,.1)
        a,w = model.distribution(self.x)
        v = self.x.clone()
        v[:,:,~panel.MASK] = torch.nan
        v[1:] = 4.
        b,u = model.distribution(v)
        torch.testing.assert_close(a[0],b[0])
        torch.testing.assert_close(w[0],u[0])
        torch.testing.assert_close(b[1:],torch.full_like(b[1:],4.))
        c,t = model.distribution(-self.x)
        torch.testing.assert_close(-a,c)
        torch.testing.assert_close(w,t)
        self.assertTrue(torch.allclose(model(2.-self.x),2.-model(self.x),atol=3.e-6))

    @torch.no_grad()
    def test_probe_ablation(self):
        a = ensemble.build("Branch",panel.MASK)
        b = ensemble.build("NoProbe",panel.MASK)
        b.load_state_dict(a.state_dict())
        first,x,spread,q = a.features(self.x)
        second,y,r,p = b.features(self.x)
        torch.testing.assert_close(first,second)
        torch.testing.assert_close(spread,r)
        torch.testing.assert_close(x[:,:4],y[:,:4])
        torch.testing.assert_close(x[:,6:],y[:,6:])
        self.assertEqual(int(y[:,4:6].count_nonzero()),0)
        self.assertGreater(int(x[:,4:6].count_nonzero()),0)
        self.assertEqual(int(p[:,[0,2]].count_nonzero()),0)
        self.assertGreater(int(q[:,[0,2]].count_nonzero()),0)
        with self.assertRaises(ValueError):
            ensemble.build("Branch",~panel.MASK)

    def test_energy(self):
        paths = torch.tensor([[[-1.],[1.]]],requires_grad=True)
        weights = torch.tensor([[.25,.75]])
        observed = torch.tensor([[1.]])
        score = ensemble.energy(paths,weights,observed)
        self.assertAlmostEqual(float(score.item()),.125,places=6)
        score.sum().backward()
        self.assertTrue(paths.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
