import unittest
import numpy as np
import torch
from evolve import panel
from pathlib import Path
from . import inputs,train,infer,calibrate


class Joint(unittest.TestCase):
    def test_budget(self):
        p=list(train.plan())
        self.assertEqual(len(p),123)
        self.assertEqual(len(p),len(set(p)))
        self.assertEqual(sum(x[3] for x in p),7848)
        for t in inputs.TASKS:
            for layout in inputs.LAYOUTS:
                names=list(map(infer.label,infer.jobs(t,layout)))
                self.assertIn("full48",names)
                self.assertEqual(len(set(names)),len(names))

    def test_actions(self):
        xy=np.argwhere(panel.MASK)
        rng=np.random.default_rng(2)
        raw=rng.normal(size=(3,5,20,20))
        q,m,s=inputs.normalize(raw,xy)
        self.assertTrue(np.all(q[:,:,~panel.MASK]==0))
        ref=rng.normal(size=(3,2,100))
        x=torch.from_numpy(inputs.pack(q,xy,ref))
        z,prior=train.unpack(x)
        np.testing.assert_allclose(z.numpy()*s+m,raw[:,:,panel.MASK],atol=2e-6)
        np.testing.assert_allclose(prior.numpy(),ref,atol=1e-6)
        torch.testing.assert_close(infer.prior_grid(x,xy),torch.from_numpy(q))
        for a in train.PRIMARY+train.CHECKS:
            model=train.Learner(a,xy)
            p=model(x)
            obj=train.objective(p,prior)
            obj.backward()
            self.assertAlmostEqual(float(obj.detach()),inputs.criterion(p.detach().numpy(),prior.numpy()),5)
            if a in ("FNO","ConvGRU"):
                torch.testing.assert_close(p,prior)

    def test_intervals(self):
        ratios=np.repeat(np.arange(1.,49.)[:,None],100,axis=1)
        ratios[:,0]*=2
        bounds=calibrate.radii(ratios,np.ones((64,100)))
        self.assertTrue((bounds["center"]==47.).all())
        self.assertTrue((bounds["field"]==94.).all())
        with self.assertRaises(ValueError):
            calibrate.radii(ratios,np.zeros((64,100)))

    def test_layout_cache(self):
        xy=np.argwhere(panel.MASK)
        alt=xy.copy()
        alt[0]=[0,0]
        q=np.random.default_rng(129).normal(size=(2,5,20,20))
        p=inputs.physical.predict(q)["SpectralProbe"]
        with inputs.layout(alt):
            v=inputs.physical.predict(q)["SpectralProbe"]
        self.assertFalse(np.allclose(p,v))
        np.testing.assert_array_equal(p,inputs.physical.predict(q)["SpectralProbe"])
