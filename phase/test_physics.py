import unittest
import numpy as np
import torch

from evolve import dispersion,panel
from . import prior,propagate,spectrum,robust


class TestPropagation(unittest.TestCase):
    def test_prior_same_initial_output(self):
        x=torch.randn(4,5,20,20)
        y=dispersion.predict(x.numpy())[0]
        for a in ("UNet","Wave","ConvGRU","FNO","Set"):
            m=prior.build(a,panel.MASK)
            pred=m(x)
            np.testing.assert_allclose(pred.detach().numpy(),y,atol=1.e-5)
            robust.robust(pred,torch.randn_like(pred)).backward()
            self.assertTrue(torch.isfinite(m.gain.grad))

    def test_constant_and_inductive(self):
        rng=np.random.default_rng(776)
        x=rng.normal(size=(5,5,20,20))
        for f in (spectrum.predict,propagate.predict):
            a,w=f(x)
            y=x.copy()
            y[0]*=3
            y[1:]+=10.
            y[:,:,~panel.MASK]=np.nan
            b,v=f(y)
            np.testing.assert_allclose(3*a[0],b[0],atol=1.e-8)
            np.testing.assert_allclose(a[1:]+10,b[1:],atol=1.e-8)
            np.testing.assert_allclose(w,v,atol=1.e-8)
            np.testing.assert_allclose(f(np.ones_like(x))[0],1.,atol=1.e-8)

    def test_covariance(self):
        for maps,p,_ in (propagate.bank(),spectrum.maps()):
            self.assertLess(abs(p.sum(1)).max(),1.e-7)
            self.assertGreater(np.linalg.eigvalsh(p).min(),-1.e-7)
            np.testing.assert_allclose(maps.sum(1),1.,atol=1.e-8)
