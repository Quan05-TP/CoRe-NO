import unittest
import numpy as np
from . import analysis_risk as A
Q,D = A.Q,A.D


class Test(unittest.TestCase):
    def test_scenarios(self):
        rng = np.random.default_rng(824622)
        order = rng.permutation(11)
        first,second = rng.normal(size=(2,11,3))
        mask = rng.integers(0,2,(4,11))
        for m,z in enumerate(Q.choose([first,second],mask,order)):
            np.testing.assert_array_equal(z,np.where(mask[m,order,None]==0,first[order],second[order]))

    def test_retain(self):
        truth = np.array([1.,1.,1.,0.,0.,1.,0.])
        score = np.ones(len(truth))
        rows = list(Q.retain(truth,score,score,score*.8))
        np.testing.assert_allclose([z[1]for z in rows],truth.mean())
        np.testing.assert_allclose([z[2]for z in rows],20.)

    def test_risk(self):
        # Competitors trade roles between panels. Per-panel rivals beat
        # the nominee in every case but no single rival beats it overall.
        n = len(D.METHODS)
        a = np.full((8,sum(Q.COUNT),n),1.)
        a[:,:,Q.T] = .5
        for j,s in enumerate(A.cells()):
            a[:,s,j] = .45
        stats,base,draws = A.evaluate(a,0,"Level",73)
        self.assertTrue(np.allclose(base,.5))
        self.assertTrue(np.allclose(draws,.5))
        r = {k["against"]:k for k in stats if k["panel"]=="Macro"}
        self.assertAlmostEqual(r["All"]["gap"],-5.)
        self.assertTrue(r["Single"]["gap"]>0)
        self.assertEqual(r["All"]["wins"],0)
        self.assertEqual(r["Single"]["passAll"],1)
        a[:,:,0] = .5
        c = np.ones((8,sum(Q.COUNT),len(D.TESTS)))*.2
        t,v = A.summaries(np.tile(a[None,None],(4,3,1,1,1)),np.tile(c[None,None],(4,2,1,1,1)))
        self.assertEqual(len(v),len(t)*8)
        self.assertEqual(len(t),4*6*(n+len(D.TESTS)*2))
        for k in t:
            if k["metric"]=="RMSE" and k["method"]=="End":
                self.assertAlmostEqual(k["risk"],.5)
            if k["metric"]=="Brier":
                self.assertAlmostEqual(k["risk"],.2)

    def test_brier(self):
        prob = np.ones((8,sum(Q.COUNT),len(D.TESTS)))*.25
        prob[:,:,Q.PRIMARY] = .2
        v,_,_ = A.evaluate(prob,1,"Level",41)
        self.assertTrue(all(z["passAll"]==1 and abs(z["gap"]-.05)<1.e-8 for z in v))

    def test_cohort(self):
        n = D.N
        d = np.ones((n,16))
        a = np.ones((n,len(D.METHODS),16))*.7
        a[:,Q.Z] *= 0.
        x,b,y = Q.comparison(d,a)
        self.assertTrue(np.all(b[:,0]==1.)and np.all(b[:,2:]==0.))
        self.assertEqual(x.shape,(3,sum(Q.COUNT),len(D.METHODS)))
        self.assertTrue(np.allclose(x[0,:,Q.T],.3))
        self.assertTrue(np.allclose(x[1,:,Q.T],.09))
        self.assertTrue(np.allclose(y[:,Q.Z],1.))
