import json,unittest,tempfile
from pathlib import Path
import numpy as np
from . import tournament as T,panels as P,paired_risk as R

class Competitive(unittest.TestCase):
    def test_difference(self):
        y=np.array([[1.,-2.],[9.,2.],[2.,3.],[7.,1.]])
        # Perfect prediction of the shift but two biased predictions.
        groups=dict(rb12=np.array([[1,0]]),rb20=np.array([[2,3]]))
        a=np.stack((y+2.,np.zeros_like(y)))
        r=T.paired_error(a,y,groups)
        np.testing.assert_allclose(r[0],0.)
        np.testing.assert_allclose(r[1],R.rms(y[[2,3]]-y[[1,0]]))

    def test_splice(self):
        z=np.arange(2*7*16).reshape(2,7,16)
        q=np.array([1,1,1,0,1,0,1])
        g=T.stack(z,q)
        np.testing.assert_array_equal(g[1:],z)
        np.testing.assert_array_equal(g[0],np.stack([z[k,j]for j,k in enumerate(q)]))
        with self.assertRaises(ValueError):T.route(z,q+1)

    def test_two_budgets(self):
        names=T.roster(T.D.CANDIDATES[0])
        sizes=[(3,1),(3,1),(2,3),(2,2),(4,2),(1,2),(1,2)]
        groups={}
        n=0
        for k,(a,b) in zip(T.PANELS,sizes):
            groups[k]=np.arange(n,n+a*b).reshape(a,b)
            n+=a*b
        shape=(2,3,len(names),8,n)
        losses=np.random.default_rng(74).uniform(.9,1.1,shape)
        losses[0,0,0]*=.5
        losses[0,1,0]*=.1
        q=np.arange(n)%2
        losses[1,0]=np.where(q,losses[1,2],losses[1,1])
        diff=losses[...,0:2].copy()
        costs=T.compress(losses,diff,groups)
        for k,indices in groups.items():
            np.testing.assert_allclose(costs[k].mean(-1),losses[...,indices.ravel()].mean(-1))
        with tempfile.TemporaryDirectory()as d:
            tmp=Path(d)
            rows=T.report(costs,names,tmp,reps=17)
            self.assertTrue(rows["timed_pilot"]["passes"])
            self.assertFalse(rows["timed_expanded"]["passes"])
            self.assertEqual(rows["timed_expanded"]["Forced"]["rival"],T.ROUTES[1]+"::"+names[0])
            np.savez(tmp/"cluster.npz",names=names,**costs)
            T.replay(tmp,reps=17)
        losses[:,0]=np.where(q,losses[:,2],losses[:,1])
        self.assertEqual(len(T.acquisition(losses,groups,names,q,q)),len(groups)*2*len(names))
