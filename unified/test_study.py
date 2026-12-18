"""Validate the fixed-arm registry through actual tiny CPU fits."""
import unittest

import numpy as np
import torch

from . import model,study,transport


class StudyTests(unittest.TestCase):
    def test_method_budgets(self):
        rng=np.random.default_rng(17)
        f=rng.normal(size=(12,16,1,6)).astype("f4")
        p=dict(f=f,q=rng.uniform(size=(12,16,2)).astype("f4"),
               context=rng.normal(size=(12,16,1,8)).astype("f4"),
               w=np.full((12,16),1/16,"f4"),y=f[...,0].copy())
        b=model.packet(p,torch.device("cpu"))
        pub={k:v for k,v in p.items() if k!="y"}
        self.assertEqual(len(set(study.METHODS)),22)
        for name in study.METHODS:
            with self.subTest(arm=name):
                if name in study.EXTRA:
                    y=transport.predict(transport.train([p],name,37),pub)
                else:
                    state,receipt=model.fit(b,name,37,steps=2,batch=32)
                    self.assertEqual(receipt["steps"],2 if name in model.NEURAL else 0)
                    y=model.predict(state,model.packet(pub,torch.device("cpu"))).numpy()
                self.assertTrue(np.isfinite(y).all())

    def test_held_out(self):
        self.assertEqual(len(study.HELD),5)
        self.assertNotIn("Combined",study.NEW)
        self.assertNotIn("Ridge",model.NEURAL)
        self.assertNotIn("Kernel",model.NEURAL)


if __name__=="__main__":
    unittest.main()
