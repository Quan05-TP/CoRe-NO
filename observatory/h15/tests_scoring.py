"""Tests for paired grouping, oracle comparisons, and decision costs. No data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np, unittest
from . import resample as rs,contest,panels_score as ps,scores_diagnostics as sd,protocol as P,score

class Tests(unittest.TestCase):
    def test_large_auc(self):
        from .mechanism import auc
        # Scores are increasing, with ties within each class.
        truth=np.arange(102400)>=52000
        self.assertAlmostEqual(auc(truth.astype(float),truth),1.)
        self.assertAlmostEqual(auc((-1.)*truth,truth),0.)
        self.assertAlmostEqual(auc(np.ones_like(truth,float),truth),.5)
        self.assertIsNone(auc(np.ones(10),np.ones(10)))

    def test_blocked(self):
        b=np.repeat(np.arange(7),19)
        ic=np.tile(np.arange(19),7)
        for kind in ("trajectory","parameters","cross"):
            w=rs.paired_weights("thermal",b,ic,kind,100).reshape(100,7,19)
            np.testing.assert_allclose(w.sum((1,2)),1.)
            np.testing.assert_allclose(w,w.sum(1,keepdims=True)*w.sum(2,keepdims=True))
            if kind=="trajectory":np.testing.assert_allclose(w.sum(2),1./7)
            if kind=="parameters":np.testing.assert_allclose(w.sum(1),1./19)
        w=rs.paired_weights("pressure",np.repeat((1,2),(100,300)),None,"trajectory",80)
        np.testing.assert_allclose(w[:,:100].sum(1),.25)
        np.testing.assert_allclose(w[:,100:].sum(1),.75)

    def test_ties_and_opponent(self):
        a=np.ones((8,400))
        b=a*1.1
        c=a*2
        c[0]=.1
        systems={"X":a,"A":b,"B":c,"Z":a}
        ids=np.arange(400)
        records,_=rs.tournament(systems,{"strong":("X",["A","B"]),"tie":("X",["Z"]),
            "positive":("X",["A"])},"pressure",ids%2,ids,100)
        r=records["strong"]
        self.assertEqual((r["wins"],r["fixed_wins"],r["opponent"]),(7,8,"A"))
        self.assertFalse(r["stable"])
        self.assertFalse(records["tie"]["stable"])
        self.assertTrue(records["positive"]["stable"])
        self.assertAlmostEqual(records["positive"]["gain"],100/11.)

    def test_schedule(self):
        for mode in ("both","wave","flow"):
            config=contest.library(mode)
            self.assertEqual(len(config["all"][1]),37 if mode=="both"else 22)
            for name,(target,others)in config.items():
                self.assertNotIn(target,others)
                self.assertEqual(len(others),len(set(others)))
            self.assertEqual(len(config["full_budget"][1]),3*len(config["all"][1]))

    def test_policy(self):
        n=42
        y=np.ones((n,16))
        x=np.ones((n,16))
        probs=np.broadcast_to([1.,-1.],(8,n,2))
        tab=np.stack((y,y*-1.),1)
        estimates=np.broadcast_to(tab,(8,n,2,16))
        def risk(act):
            return sd.plan_scores(y,x,estimates,np.full((8,n),act),probs,np.zeros(8,int),["one","two"])
        self.assertEqual(risk(0)["hit"],1.)
        self.assertEqual(risk(1)["chosen"],2.)
        self.assertEqual(risk(0)["uniform"],1.)
        self.assertEqual(risk(1)["regret"],2.)
        self.assertAlmostEqual(risk(1)["vs_hold"],-100.)
        self.assertEqual(risk(1)["pairwise_correct"],1.)

    def test_reduction(self):
        ten=np.random.default_rng(727).random((5,8,21))
        blocks=np.arange(21)%7
        ic=np.arange(21)//7
        f,j=rs.reduce(ten,blocks,ic,"thermal","cross",200)
        w=rs.paired_weights("thermal",blocks,ic,"cross",200)
        z=rs.weights(np.arange(8),200,np.random.default_rng(76519))
        np.testing.assert_allclose(f,ten.mean(1)@w.T)
        np.testing.assert_allclose(j,np.einsum("msn,rn,rs->mr",ten,w,z))

if __name__=="__main__":unittest.main()
