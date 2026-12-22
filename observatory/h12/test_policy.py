"""No target data. Audit the two-stage reads and check Gaussian sign risk."""
import argparse
import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from observatory import design
from observatory.h11 import policy as old
from observatory.h11.test_policy import Recorder
from . import policy as p


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(1414)
        cls.x=rng.standard_normal((21,5,20,20))
        cls.y=rng.standard_normal((21,2,100))
        cls.d=np.arange(len(cls.x))%2
        cls.p=p.fit(cls.x,cls.y,cls.d)
        cls.pilot=cls.x[:,:,cls.p.first[:,0],cls.p.first[:,1]]

    def test_menu(self):
        q=self.p
        self.assertEqual(q.layouts.shape,(8,15,2))
        self.assertEqual(q.extra.shape,(8,5,2))
        self.assertEqual(q.first.shape,(10,2))
        self.assertEqual(len(np.unique(q.layouts,axis=0)),8)
        for k,xy in enumerate(q.layouts):
            design._check(xy)
            self.assertTrue((np.diff(xy@[20,1])>0).all())
            self.assertEqual(set(map(tuple,xy)),set(map(tuple,q.first))|set(map(tuple,q.extra[k])))
        former=old.fit(self.x,self.y,self.d)
        np.testing.assert_array_equal(former.layouts,q.layouts[:6])
        np.testing.assert_allclose(former.risks,q.risks[:6],rtol=1.e-11)
        for a,b in zip(former.acquire(self.x,"Active"),q.acquire(self.x,"H11")):
            np.testing.assert_array_equal(a,b)

    def test_reads(self):
        for arm in p.ARMS:
            with self.subTest(arm=arm):
                a=Recorder(self.x)
                z,k=self.p.acquire(a,arm)
                self.assertEqual(a.requests,[50*len(a),25*len(a)])
                self.assertEqual(a.visits.max(),1)
                np.testing.assert_array_equal(a.visits.sum((1,2,3)),75)
                self.assertFalse(a.visits[:,:,5:15,5:15].any())
                for i,j in enumerate(k):
                    row,col=self.p.layouts[j].T
                    np.testing.assert_array_equal(z[i],self.x[i][:,row,col])
                poisoned=np.where(a.visits,self.x,np.nan)
                z2,k2=self.p.acquire(poisoned,arm)
                np.testing.assert_array_equal(z,z2)
                np.testing.assert_array_equal(k,k2)
                swapped=self.x.copy()
                swapped[a.visits.astype(bool)]=0.
                row,col=self.p.first.T
                swapped[:,:,row,col]=self.pilot
                np.testing.assert_array_equal(k,self.p.acquire(swapped,arm)[1])

    def test_decision(self):
        q=self.p
        x=self.pilot
        scores=q.scores(x)
        self.assertEqual(scores.shape,(len(x),len(p.NAMES)))
        np.testing.assert_array_equal(q.select(x,"Active"),scores.argmax(1))
        np.testing.assert_allclose(q.scores(5-7*x[::-1]),scores[::-1],atol=1.e-11)
        np.testing.assert_allclose(q.scores(np.tile(x,(5,1,1))),np.tile(scores,(5,1)),atol=1.e-11)
        scores[:,q.fixed]-=p.SWITCH
        self.assertGreaterEqual(scores.min(),-1.e-12)
        self.assertLessEqual(scores.max(),1.+1.e-10)
        np.testing.assert_array_equal(q.select(np.ones_like(x),"Active"),q.fixed)
        constant=np.repeat(x[:,:1],5,axis=1)
        np.testing.assert_array_equal(q.select(constant,"Active"),q.fixed)
        for arm in p.ARMS:
            self.assertEqual(q.select(x[:0],arm).shape,(0,))
        with self.assertRaises(ValueError):
            q.select(x,"unknown")
        with self.assertRaises(ValueError):
            q.select(np.full_like(x,np.nan),"Active")

    def test_optimal_fixed(self):
        y=np.zeros_like(self.y)
        xy=self.p.layouts[-1]
        y[:,1].reshape(-1,10,10)[:,3:7,3:7]=old._prediction(
            design.read(self.x,xy),p._bank()[-2][-1]).reshape(-1,4,4)
        q=p.fit(self.x,y,self.d)
        self.assertEqual(q.fixed,7)
        self.assertLess(q.risks[-1],1.e-24)
        np.testing.assert_array_equal(q.select(self.pilot,"Fixed"),7)
        np.testing.assert_array_equal(q.select(self.pilot,"Random"),
                                      np.random.default_rng(p.SEED).integers(8,size=len(self.x)))

    def test_conditional_variance(self):
        # Direct augmented kriging system, including a free common level.
        table,noise=old._table()
        a=old._history(self.p.first)
        f=np.column_stack((old.CENTER,np.full(16,2)))
        dd=old._response(table,f)-old._response(table,f-[0,0,1])
        obs=old._cov(table,a,a)+noise[:,None,None]*np.eye(50)
        kkt=np.ones((len(noise),51,51))
        kkt[:,50,50]=0.
        kkt[:,:50,:50]=obs
        rhs=np.zeros((len(noise),51,16))
        rhs[:,:50]=old._response(table,a)
        cov=dd-rhs.transpose(0,2,1)@np.linalg.solve(kkt,rhs)
        mode=p._modes()
        np.testing.assert_allclose(mode.T@mode,np.eye(16),atol=1.e-12)
        np.testing.assert_allclose(np.diagonal(mode.T@cov@mode,axis1=1,axis2=2),
                                   self.p._var,rtol=1.e-9,atol=1.e-10)

    def test_conflicting_signs(self):
        # Two equally plausible signs. The first proposed observation
        # separates them; the second has equal marginal variance but no link.
        from unittest.mock import patch
        w=np.array([[.5,.5]])
        scale=np.ones_like(w)
        mean=np.array([[[-2.]*16,[2.]*16]])@p._modes().T
        var=np.ones((2,16))
        z=np.ones((1,1))
        coeff=np.array([[[-1.]],[[1.]]])
        bb=np.ones((2,1,1))
        bd=np.zeros((2,1,16))
        with patch.object(old,"_evidence",return_value=(z,w,scale,mean)):
            score=p._score(z,None,[(coeff,bb,bd),(coeff*0.,2*bb,bd)],var)
        sign=p._sign(np.array([2.]),np.ones(1))[0].item()
        np.testing.assert_allclose(score,[[sign**2/2.,0.]],atol=1.e-12)

    def test_sign_stein_identity(self):
        # Gaussian with E[D]=.7, var(D)=1.2 and cov(B,D)=.45.
        rng=np.random.default_rng(512)
        d=rng.normal(.7,np.sqrt(1.2),400000)
        b=.45*(d-.7)/1.2+rng.standard_normal(len(d))
        sign,slope=p._sign(np.array([.7]),np.array([1.2]))
        self.assertAlmostEqual(float(sign[0]),float(np.sign(d).mean()),delta=.004)
        self.assertAlmostEqual(float(.45*slope[0]),float(np.mean(b*np.sign(d))),delta=.005)


def diagnostic(src):
    manifest=json.loads((src/"manifest.json").read_bytes())
    for fold in design.DOMAINS:
        keys=[s for s in design.DOMAINS if s!=fold]
        x,y,d,_=design._load(src,manifest,keys,"train")
        start=time.perf_counter()
        q=p.fit(x,y,d)
        print(fold,"fit_s",round(time.perf_counter()-start,3),"fixed",q.fixed)
        start=time.perf_counter()
        scores=q.scores(x[:,:,q.first[:,0],q.first[:,1]])
        print("decision_s",round(time.perf_counter()-start,3))
        for task in keys:
            v=scores[d==task]
            choices=np.bincount(v.argmax(1),minlength=len(p.NAMES))
            v[:,q.fixed]-=p.SWITCH
            print(task,choices,"median_max_gain",np.median(v.max(1)))


if __name__=="__main__":
    if "--source" in sys.argv:
        parser=argparse.ArgumentParser()
        parser.add_argument("--source",type=Path,required=True)
        diagnostic(parser.parse_args().source)
    else:
        unittest.main()
