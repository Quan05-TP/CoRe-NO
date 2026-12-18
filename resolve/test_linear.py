import json
from pathlib import Path
import unittest
import numpy as np

from . import linear
from evolve import panel
from latent import bank


class Linear(unittest.TestCase):
    def test_oracle(self):
        data = linear.matrices()
        opt = linear.oracle(data)
        v, lag = bank._bank(tuple(np.argwhere(panel.MASK).ravel()))[3:5]
        self.assertEqual(opt.shape,(44,2))
        np.testing.assert_allclose(opt[:,0],v.mean(1),atol=1e-9)
        np.testing.assert_allclose(opt[:,1],(v[:,:100]+v[:,100:]-2*lag).mean(1),atol=1e-9)
        m,d,summary = linear.solve(tuple(q[:1] for q in data))
        self.assertAlmostEqual(summary["upper"],1.,places=8)
        np.testing.assert_allclose(m.sum(0),1.,atol=1e-9)
        np.testing.assert_allclose(d.sum(0),0.,atol=1e-9)

    def test_published_dual(self):
        data = linear.matrices()
        record = json.loads(Path(__file__).with_name("results").joinpath("linear.json").read_bytes())
        ref = linear.oracle(data)
        w = np.asarray(record["law_endpoint_weights"]).ravel()
        self.assertTrue((w>=0).all())
        self.assertAlmostEqual(w.sum(), 1.)
        _,_,risk = linear.weighted(data,w,ref)
        self.assertAlmostEqual(float(w@risk.ravel()),record["lower"],places=8)
        self.assertLess(record["upper"]-record["lower"],2e-6)
        self.assertGreaterEqual(record["upper"],record["lower"])
