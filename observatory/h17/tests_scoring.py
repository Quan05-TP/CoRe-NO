"""Fail-closed offline checks for selection, utility and clustered resampling."""
import unittest
import numpy as np
from . import assess as A,tournament as T,seal,matrix as B
from ..h15 import resample as R
class Tests(unittest.TestCase):
    def test_inventory(self):
        jobs=seal.inventory()
        n=sum(k[0]=="main"and B.dense(t[3])for k,t in jobs.items())
        self.assertEqual(len(jobs),1782)
        self.assertEqual(n,384)
        self.assertEqual(6+112+2*len(jobs)+sum(k[0]!="classical"for k in jobs)+2*n,6122)
        for mode in B.REGIMES:
            for arm in B.NOMINEES:
                for k,(subject,opponents)in T.library(mode,arm).items():
                    self.assertNotIn(subject,opponents,k)
                    self.assertTrue(opponents,k)
                    self.assertEqual(len(set(opponents)),len(opponents),k)
    def test_depth_and_lag(self):
        shell=A.shell()
        self.assertEqual([int((shell==j).sum())for j in range(1,6)],[36,28,20,12,4])
        x=np.random.default_rng(269).standard_normal((24,5,16))
        y=np.roll(x,1,axis=1)
        z=A.aligned(np.stack([y]*8),x)
        self.assertAlmostEqual(z["previous"],1.)
        self.assertEqual(z["previous_wins"],8)
        self.assertLess(z["aligned"],.3)
    def test_shares(self):
        x=np.random.default_rng(7691).standard_normal((43,16))
        x[1]=0.
        p=np.stack([x]*8)
        v=np.zeros((8,len(x),21))
        v[...,15]=np.sqrt((x*x).mean(1))
        a=p@A.U
        d=dict(raw=p,prob=np.ones_like(p),rate=np.full_like(p,.5),
               soft=np.ones_like(p),decision=A.A[v.argmax(-1)],utility=v,
               credit=(a*a)/np.maximum(1.e-30,16*v[...,15,None]))
        A.add_decisions(d)
        r=A.utility(d,x)
        self.assertAlmostEqual(r["regret"],0.)
        self.assertAlmostEqual(r["false_cost"],0.)
        self.assertAlmostEqual(r["predicted_gain"],r["actual_gain"])
        self.assertAlmostEqual(sum(b["predicted"]for b in r["bands"]),r["actual_gain"])
        d["decision"][0,4]=0.
        with self.assertRaises(ValueError):A.utility(d,x)
    def test_designed_blocks(self):
        x=np.arange(22)
        unit=x.repeat(22)
        v=np.array([x%4,x//4]).T.repeat(22,axis=0)
        meta=dict(condition=v,unit=unit)
        vals=np.tile(unit,(8,1))
        group={"race":("p",["a","b"])}
        trial=dict(p=vals+1.,a=vals+2.,b=23.-vals)
        agg,boot=T.draw_thermal(trial,group,meta,100)
        self.assertEqual(len(boot),6)
        for k in T.KEYS:
            np.testing.assert_allclose(boot["race",k],boot["race",k+"_seed"],atol=1.e-10)
        w=T.cluster(x,100,7627)
        np.testing.assert_allclose(w.sum(1),1.)
        z=x@w.T
        np.testing.assert_allclose(boot["race","run"],R.ratio(z+1,np.minimum(z+2,23-z)))
        v[1,0]+=1
        with self.assertRaises(ValueError):T.draw_thermal(trial,group,meta,100)
    def test_equal_observation_choice(self):
        from . import outcomes as O
        a=np.arange(2*3*4).reshape(2,3,4)
        action=np.array([[0,1,1],[1,0,1]])
        pred=O.choose({k:dict(v=a*i,w=a[...,None]*i)for i,k in enumerate(B.PLANS)},action)
        np.testing.assert_array_equal(pred["v"],action[...,None]*a)
        np.testing.assert_array_equal(pred["v"],pred["w"][...,0])

if __name__=="__main__":unittest.main()
