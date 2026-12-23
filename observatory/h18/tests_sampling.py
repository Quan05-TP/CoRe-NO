"""Validate joint and grouped bootstrap logic on clustered fabricated risks."""
import unittest
import numpy as np
from . import tournament as T,outcomes as O
from ..h15 import resample as R


def sample():
    block=np.repeat(["inclusions","discontinuous","maze","forced","volume","smoke"],O.cohort.SIZES)
    unit=np.r_[np.arange(800),np.repeat(800+np.arange(39),8)]
    shard=np.r_[np.repeat(np.arange(6),100),np.repeat(6+np.arange(40),5),np.repeat(46+np.arange(39),8)]
    return dict(block=block,unit=unit,shard=shard)

class Sample(unittest.TestCase):
    def test_agreement(self):
        meta=sample()
        for j,group in enumerate(T.TRANSFER):
            v=T.weights(group,meta,93)
            ix=O.split()[group]
            for k,w in v.items():
                np.testing.assert_allclose(w.sum(1),1.)
                labels=meta[k][ix]
                for a in np.unique(labels):
                    cells=w[:,labels==a]
                    self.assertEqual(float(np.ptp(cells,axis=1).max()),0.)
                for b in np.unique(meta["block"][ix]):
                    idx=meta["block"][ix]==b
                    np.testing.assert_allclose(w[:,idx].sum(1),idx.mean())

    def test_unreduced(self):
        meta=sample()
        rng=np.random.default_rng(378)
        for group in T.TRANSFER:
            n=len(O.split()[group])
            v=rng.uniform(.5,2.,size=(3,8,n))
            names=("sys","first","second")
            table=dict(zip(names,v))
            a,b=T.contest(table,{"key":("sys",["first","second"])},meta,group,117)
            for k,w in T.weights(group,meta,117).items():
                z=R.weights(np.arange(8),117,np.random.default_rng(76519))
                m=np.einsum("msn,bn->msb",v,w)
                paired=(m*z.T[None]).sum(1)
                for label,d in ((k,m.mean(1)),(k+"_seed",paired)):
                    delta=R.ratio(d[0],d[1:].min(0))
                    np.testing.assert_allclose(delta,b["key",label],atol=1.e-10)
            self.assertEqual(a["key"]["wins"],int((v[0].mean(1)<v[1:].mean(2).min(0)).sum()))

    def test_crossing(self):
        a=np.ones((8,200))
        b=.8*a
        b[4:]=1.3
        t={"same":a,"first":b,"second":b[::-1]}
        x,_=T.contest(t,{"race":("same",["first","second"])},sample(),"Forced",71)
        self.assertGreater(x["race"]["gain"],0.)
        self.assertEqual(x["race"]["wins"],0)
        self.assertFalse(x["race"]["stable"])

    def test_reject_empty(self):
        a=np.zeros((8,152))
        with self.assertRaisesRegex(ValueError,"j"):
            T.contest({"a":a},{"j":("a",["a"])},sample(),"Smoke",10)
