"""Behavioral and information-budget tests for conditional updates."""
from unittest import TestCase
import numpy as np
from . import identified, anchor_controls, identified_run
from .test_conditional import sample


class ResponseTests(TestCase):
    def test_dirichlet(self):
        t = np.linspace(.01,.99,32)
        a = np.vstack([np.column_stack((t,np.full_like(t,c)))[:,::d]
                       for c in (0.,1.) for d in (1,-1)])
        x = np.zeros((1,len(a),7))
        x[0,:,:2] = a
        x[0,:,2] = 1
        x[0,:,4] = 2
        q = np.array([[[.5,.3],[.5,.7],[.15,.1]]])
        result = identified.boundary_lift(dict(x=x,xm=x[:,:,2]>0),q)
        np.testing.assert_allclose(result,2.,atol=.002)
        x[0,0,0:2] = .5
        self.assertIsNone(identified.boundary_lift(dict(x=x,xm=x[:,:,2]>0),q))

    def test_cross_channel_impulse(self):
        rng = np.random.default_rng(125)
        st = dict(q=rng.random((5,3,2)),mu=np.zeros(2),sd=np.ones(2))
        fit = np.repeat(rng.normal(size=(5,3,1)),2,axis=-1)
        query = rng.random((2,8,2))
        fields = identified.conditioned(st,fit,np.zeros_like(query),query,
                                         np.array([[[1.e7,0.]],[[1.e9,0.]]]))
        self.assertLess(np.abs(fields['bounded'][...,1]).max(),10.)
        self.assertGreater(np.abs(fields['hybrid'][...,1]).max(),1.e4)

    def test_identical_input_and_order(self):
        s,z,a = sample(True)
        for method,arms in [(lambda s,z,k:identified.evaluate(s,z,k,True),identified_run.ANCHORED),
                            (anchor_controls.anchored,anchor_controls.ARMS)]:
            out = list(method(s,dict(z,**a),2))
            self.assertEqual(tuple(m for m,_,_ in out),arms)
            for _,x,_ in out:
                self.assertEqual(x.shape,z['q'].shape)
                self.assertTrue(np.isfinite(x).all())
            with self.assertRaises(ValueError):
                list(method(s,dict(z,**a,y=a['ay']),2))
        with self.assertRaises(ValueError):
            list(identified.evaluate(s,dict(z,**a),2,False))
