"""Small public checks on the criteria used for the independent trial."""
import unittest
import numpy as np
import torch
from . import matches as B,exterior as E,select as D,policy,lock,run,calibrate
from ..h20 import fit,utility,stream as S

class TestMatched(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(len(set(run.cases())),1120)
        self.assertEqual(len(set(B.NEURAL)),70)
        self.assertEqual(len(set(B.NEURAL)|set(B.M.CLOSED)),83)
        self.assertTrue(set(D.SCREEN)<=set(B.NEURAL))
        self.assertTrue(set(D.DEV_SEEDS).isdisjoint(fit.SEEDS))
        self.assertEqual(len(set(E.permutation())),sum(E.N))
        self.assertTrue(set(run.FIELDS+run.RADIAL)<=set(B.NEURAL))
        for arm in B.ALIGNED:
            for mode in B.MODES:
                model=B.build(arm,mode,{"fit":[(torch.eye(75),torch.randn(75,16))]})
                self.assertEqual(lock.outputs(arm)["fields"][1],model.rank)
    def test_selection(self):
        d={}
        for seed in D.DEV_SEEDS:
            for mode in B.MODES:
                for i,key in enumerate(D.SCREEN):
                    r=dict(mode=mode,arm=key,seed=seed,cap=B.CAP,fixed_steps=B.FIXED,batch=B.BATCH,
                           checks=[[B.FIXED,B.CAP-1.,.9,[.9]*12]],chosen=B.FIXED,hist=[float(i)]*6)
                    d[D.name(seed,mode,key)]=r
        self.assertEqual(D.nominate(d)["primary"],D.CANDIDATES[-1])
        r["checks"][0][1]=B.CAP+.01
        self.assertRaises(ValueError,D.nominate,d)
    def test_columns(self):
        u=np.random.default_rng(9317)
        x=u.normal(size=(512,S.N)).astype("f4")
        f=utility.features(x,np.arange(16))
        model=utility.LeastSquares(f,u.normal(size=(len(x),1)),np.ones(len(x)),.3,64)
        a,s,v,r=policy.acquire(model,x)
        q=np.take_along_axis(x,r,1)
        np.testing.assert_array_equal(q,v)
        # Modifying any unacquired column leaves routing and readings unchanged.
        other=np.full_like(x,-731.)
        np.put_along_axis(other,r,q,1)
        for a0,b0 in zip((a,s,v,r),policy.acquire(model,other)):
            np.testing.assert_array_equal(a0,b0)
        for k,mode in enumerate(B.MODES):
            take=B.inputs(x,mode,"cpu").numpy()
            np.testing.assert_array_equal(q[a==k],take[a==k])
        self.assertRaises(ValueError,policy.predict,model,x)
    def test_calibration(self):
        rng=np.random.default_rng(63987)
        x=rng.normal(size=(240,75))
        y=rng.normal(size=(240,16))
        a=.3*y+.1*rng.standard_normal(y.shape)
        a[:36]=0.
        y[:10]=0.
        v=calibrate.moments(y,a)
        f=calibrate.predictor(x,a)
        model=utility.LeastSquares(f,v,np.ones(len(x)),.28,64)
        z=calibrate.forecast(model,x,a)
        self.assertTrue(np.all(np.isfinite(z)))
        self.assertTrue(np.all(z[:,3]<=z[:,4]+1.e-8))
        for i in (0,53,88):
            np.testing.assert_allclose(calibrate.forecast(model,x[i:i+1],a[i:i+1])[0],z[i],
                                       atol=1.e-9,rtol=1.e-8)
