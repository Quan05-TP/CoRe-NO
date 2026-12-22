"""Generated histories only."""
import unittest
import numpy as np
import torch

from . import stress


class TestStress(unittest.TestCase):
    def test_hidden(self):
        p = stress.policy.Policy(np.zeros(len(stress.policy.NAMES)))
        d, info = stress.hidden(p.layouts)
        self.assertEqual(info["rows"],195)
        self.assertLess(info["max_obs_residual"],1.e-10)
        self.assertGreater(info["min_singular"],1.e-5)
        h = (d[1]-d[0])[stress.CENTER]
        self.assertAlmostEqual(np.mean(h*h),.36)
        x = np.random.default_rng(734).normal(size=(32,len(h)))
        np.testing.assert_allclose(((x-h)**2+(x+h)**2).mean(1)/2,(x*x).mean(1)+.36)

    def test_corruptions(self):
        x,y = stress.waves(212,8)
        fast,v = stress.waves(212,8,2*stress.SPEED)
        np.testing.assert_array_equal(x[:,0],fast[:,0])
        self.assertTrue(np.any(y!=v))
        z = x[:,:,4,:15]
        faults = dict(stress.corrupt(z,np.random.default_rng(7)))
        for q in faults.values():
            np.testing.assert_array_equal(q[:,:4],z[:,:4])
        np.testing.assert_allclose(faults["reverse"][:,-1]+z[:,-1],2*z[:,-2])
        for a in stress.NOISE:
            q = faults["noise_"+str(a)]
            np.testing.assert_allclose(np.mean((q[:,-1]-z[:,-1])**2,1),a*a*np.mean(z*z,(1,2)))

    def test_alarms(self):
        x = np.array([0.,1.,1.,3.])
        self.assertEqual(stress.auc(x,x),.5)
        self.assertEqual(stress.auc(x+4,x),1.)
        self.assertEqual(stress.threshold(torch.arange(48.)).item(),43.)
        a = dict(support=x,probe=x[::-1])
        row = stress.summarize("t",0,a,a,x)
        self.assertEqual(row["both_quiet"],.5)
        self.assertEqual(row["support_alarm"],.25)
        self.assertEqual(row["probe_auc"],.5)
