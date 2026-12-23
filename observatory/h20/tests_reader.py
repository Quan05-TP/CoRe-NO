import unittest
import torch
import numpy as np
from . import reader,stream,actions,fit

class TestReader(unittest.TestCase):
    def test_masks(self):
        a=fit.masks(812,512)
        self.assertTrue((a[:,:16]).all())
        self.assertTrue((a.sum(1)==75).all())
        self.assertTrue((a[::8]==fit.static("Twelve")).all())
        self.assertTrue((a[1::8]==fit.static("Thermal1Now")).all())

    def test_observation_priorities(self):
        for p in ("long","strips","recent"):
            a=actions.plan(p)
            self.assertEqual(len(np.unique(a)),75)
            np.testing.assert_array_equal(np.arange(16),a[:16])
            self.assertEqual(actions.as_mask(a[None]).sum(),75)
        lag=np.array(stream.GRID)[:,2]
        self.assertLess(lag[actions.plan("long")].mean(),lag[actions.plan("recent")].mean())

    def test_fixed_budget(self):
        rng=np.random.default_rng(202)
        x=torch.as_tensor(rng.normal(size=(12,stream.N)),dtype=torch.float32)
        mask=torch.as_tensor(fit.masks(813,len(x)))
        for label in ("direct","phase","rigid"):
            for g in (4,8):
                m=reader.Masked(label,g,48,12)
                y=m(x,mask)
                self.assertTrue(y.shape==(12,16)and y.isfinite().all())
                y.sum().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()for p in m.parameters()))
                torch.testing.assert_close(y,m(torch.where(mask,x,torch.nan),mask))
                torch.testing.assert_close(y*3.,m(3.*x+.275,mask))
                with self.assertRaises(ValueError):
                    fit.score(m,x,torch.ones_like(mask),device="cpu")
    def test_draws(self):
        gen=torch.Generator().manual_seed(29)
        sizes=np.arange(28,40)
        boundaries=np.cumsum(np.r_[0,sizes])
        pools=fit.samples(sizes,288,"cpu")
        for _ in range(20):
            k=fit.sample(pools,gen).view(12,-1).numpy()
            self.assertTrue(np.all(k>=boundaries[:-1,None])and np.all(k<boundaries[1:,None]))
