"""Leakage and invariant tests of the two block prediction banks."""
import unittest
import numpy as np
from . import block_model, block_bridge, block_range
from .driver_basis import basis
from .test_driver_basis import _example


class BlockBanks(unittest.TestCase):
    def setUp(self):
        self.s=_example(8,22)
        self.z=_example(3,23)
        self.s['y']=np.random.default_rng(2).normal(size=(8,8,2))
        self.s['q'][:]=self.s['q'][0]

    def test_double_holdout(self):
        s,z=self.s,self.z
        x,t=basis(s,z,0)
        valid=s['w']>0
        held=block_model.folds(s['q'],valid,0)[0]
        target=held&(np.arange(8)[:,None]%4==0)
        alt=s['y'].copy()
        alt[held]+=70
        alt[::4]-=100
        def predictions(y):
            m=block_model.predict_bank(x,t,y,s['w'],0)[1]
            b=block_bridge.bank(x,t,s['q'],z['q'],s['w'],y,0)[0][:,1]
            return [a[:,target.ravel()] for a in (m,b)]
        for a,b in zip(predictions(s['y']),predictions(alt)):
            self.assertGreater(a.size,0)
            np.testing.assert_allclose(a,b,atol=1.e-10)

    def test_constant_and_labels(self):
        self.s['y'][:]=[2.,-1.]
        for f in (block_model.evaluate,block_bridge.evaluate,block_range.fit):
            for name,pred,_ in f(self.s,self.z,0,1):
                np.testing.assert_allclose(pred,np.broadcast_to([2.,-1.],pred.shape),atol=1.e-8)
            with self.assertRaises(ValueError):
                list(f(self.s,dict(self.z,y=True),0,1))

    def test_bounded_and_replay(self):
        y=self.s['y']
        a={k:v for k,v,_ in block_bridge.evaluate(self.s,self.z,16,0)}
        b={k:v for k,v,_ in block_range.fit(self.s,self.z,16,0)}
        np.testing.assert_allclose(a['bridge'],b['distance_raw'])
        np.testing.assert_allclose(a['matched'],b['object_raw'])
        for name in ('overlap','distance_bounded','object_bounded'):
            self.assertTrue(np.all(b[name]>=y.min((0,1))))
            self.assertTrue(np.all(b[name]<=y.max((0,1))))
