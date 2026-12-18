import unittest

import numpy as np
import torch

from candidate import physics,stats
from evolve import panel
from . import model,modes,local,physical,predict,score


class Tests(unittest.TestCase):
    def test_exact_decomposition(self):
        r,e,p,d,q=modes.banks()
        prior,precision,det=physics._maps(tuple(np.argwhere(panel.MASK).ravel()))
        ref=prior.reshape(72,75,2,100)
        np.testing.assert_allclose(r[:,0].sum(1),ref.mean(2),atol=1.e-8)
        np.testing.assert_allclose(r[:,1].sum(1),ref[:,:,1]-ref[:,:,0],atol=1.e-8)
        np.testing.assert_allclose(p,precision,atol=1.e-5)
        np.testing.assert_allclose(d,det,atol=1.e-8)
        self.assertTrue(np.all(e>=0))
        for j,(ids,held) in enumerate(modes.partition()):
            for col in held[:len(held)//2]%15:
                proj=q[:,int(j>0),:,:,:,col]
                self.assertEqual(abs(proj[...,np.setdiff1d(np.arange(75),ids)]).max(),0.)
                np.testing.assert_allclose(proj.sum((2,3)),np.tile([1.,0.],(72,1)),atol=1.e-8)

    def test_initializer_and_support(self):
        torch.manual_seed(8)
        x=torch.randn(4,5,20,20)
        x[:,:,~panel.MASK]=float("nan")
        for module,prior in [(model,physics.predict(x.numpy())["Physics"]),
                              (local,physical.predict(x.numpy())["SpectralProbe"])]:
            for a in module.ARMS:
                net=module.build(a,panel.MASK)
                y=net(x)
                np.testing.assert_allclose(y.detach().numpy(),prior,atol=2.e-6)
                model.objective(y,torch.ones_like(y)).backward()
                gradients=[p.grad for p in net.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertTrue(any(torch.any(g!=0.) for g in gradients))

    def test_independent(self):
        x=torch.randn(4,5,20,20)
        net=model.Model("Scope")
        torch.nn.init.normal_(net.net[-1].weight)
        net.eval()
        torch.testing.assert_close(net(x)[:1],net(x[:1]),rtol=1.e-5,atol=1.e-5)
        torch.testing.assert_close(net(-x),-net(x),rtol=1.e-5,atol=1.e-5)
        net.arm="Blind"
        self.assertTrue(torch.all(net.extract(x)[0][...,6:]==0.))

    def test_comparisons(self):
        self.assertEqual(len(set(score.ALL)),118)
        self.assertEqual(len(score.DEPLOYED),103)
        self.assertEqual(len(predict.HISTORY),70)
        for arm in score.CANDIDATES:
            for key,group in score.controls(arm).items():
                self.assertNotIn(arm,group)
                self.assertTrue(set(group).issubset(score.ALL))
                if key in ("full","original","matched"):
                    self.assertTrue(set(group).issubset(score.DEPLOYED))
        self.assertEqual(stats._weights("Shear",("a-1","b-1","b-2"),100)[-1],2)

    def test_depth(self):
        x=np.zeros((8,64,2,10,10))
        x[:,:,0,3:7,3:7]=1.
        vals,r=score.errors(x.reshape(8,64,2,100),np.zeros((64,2,100)))
        self.assertAlmostEqual(r["change"],.4)
        self.assertAlmostEqual(r["change_center"],1.)
        self.assertAlmostEqual(r["change_edge"],0.)
        self.assertAlmostEqual(r["change_core"],4./6)
        self.assertAlmostEqual(r["field"],np.sqrt(.08))
