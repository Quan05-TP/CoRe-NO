"""Synthetic checks, including seed isolation and paired future leads."""
import json
import unittest

import numpy as np

from .distribution import diagnostics


class Distribution(unittest.TestCase):
    def test_exact_scores(self):
        v=np.empty((1,1,2,2,100))
        v[:,:,0,0]=1.
        v[:,:,0,1]=-1.
        v[:,:,1]=-v[:,:,0]
        r=diagnostics(v,np.array([[[.25,.75]]]),v[0,:,1])
        self.assertAlmostEqual(r["field_energy"],.125)
        self.assertAlmostEqual(r["change_energy"],.25)
        self.assertEqual(r["field_point_rmse"],.5)
        self.assertEqual(r["field_uniform_rmse"],1.)
        self.assertEqual(r["change_weight_gain_pct"],50.)
        self.assertEqual(r["change_oracle_rmse"],0.)
        self.assertEqual(r["change_oracle_gap"],1.)
        self.assertEqual(r["change_width90"],4.)
        self.assertEqual(r["field_relative_width90"],2.)
        self.assertEqual(r["change_coverage90"],1.)
        self.assertAlmostEqual(r["change_cosine"],1.)
        self.assertEqual(r["change_pooled_skill"],.75)
        self.assertEqual(r["effective_members"],1.6)
        self.assertIsNone(r["change_relative_width90"])
        self.assertAlmostEqual(r["field_spread"],np.sqrt(.75))
        json.dumps(r,allow_nan=False)

    def test_marginal_weights(self):
        v=np.zeros((2,1,3,2,100))
        v[:,:,0]=200.
        v[:,:,2]=-200.
        w=np.array([[[.01,.98,.01]],[[.5,0.,.5]]])
        r=diagnostics(v,w,np.ones((1,2,100)))
        self.assertEqual(r["field_coverage90"],.5)
        self.assertEqual(r["field_width90"],200.)
        self.assertEqual(r["change_width90"],0.)
        self.assertEqual(r["field_point_rmse"],1.)
        self.assertIsNone(r["change_pooled_skill"])
        self.assertIsNone(r["change_cosine"])
        self.assertIsNone(r["change_weight_gain_pct"])
        json.dumps(r,allow_nan=False)

    def test_no_seed_averaging(self):
        v=np.ones((8,4,8,2,100))
        v[:4]*=-1
        w=np.full((8,4,8),.125)
        out=diagnostics(v,w,np.zeros((4,2,100)))
        self.assertEqual(out["field_point_rmse"],1.)
        self.assertEqual(out["field_energy"],1.)
        self.assertEqual(out["field_coverage90"],0.)
        self.assertEqual(out["field_spread"],0.)
        self.assertEqual(out["members"],8)

    def test_random_vs_full_pairwise(self):
        rng=np.random.default_rng(39)
        v=rng.normal(size=(8,5,8,2,100))
        w=rng.dirichlet(np.ones(8),size=(8,5))
        t=rng.normal(size=(5,2,100))
        def rms(x):
            return np.sqrt(np.mean(x*x,axis=(-1,-2)))
        ref=(rms(v-t[None,:,None])*w).sum(2)
        ref-=.5*(rms(v[:,:,:,None]-v[:,:,None])*w[:,:,:,None]*w[:,:,None]).sum((2,3))
        out=diagnostics(v,w,t)
        self.assertAlmostEqual(out["field_energy"],ref.mean())
        self.assertAlmostEqual(out["change_energy"],
                               diagnostics(v[:,:,::-1],w[:,:,::-1],t)["change_energy"])
        self.assertAlmostEqual(out["change_point_rmse"],diagnostics(v+1,w,t+1)["change_point_rmse"])

    def test_malformed_data(self):
        v=np.zeros((1,2,1,2,100))
        w=np.ones((1,2,1))
        t=np.zeros((2,2,100))
        self.assertEqual(diagnostics(v,w,t)["field_energy"],0.)
        for args in ((v,w+1,t),(v,-w,t),(v,w,t+np.nan),(v,w,t[:1]),(v[:,:,:,:1],w,t)):
            with self.assertRaises(ValueError):
                diagnostics(*args)


if __name__=="__main__":
    unittest.main()
