import unittest
import numpy as np
from .sequential import Ledger,tree,branch,GAPS
from .branch_probe import feature,learn
from .cut_plan import SITES,packet


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.n=40
        rng=np.random.default_rng(982221)
        self.raw=rng.normal(size=(self.n,5,len(SITES))).astype("f")
        self.clock=np.broadcast_to(np.arange(5),(self.n,5))
        self.rows=np.arange(self.n)
        # External requested actions are independent of options and values.
        self.actions=np.arange(self.n)%4

    def test_routes(self):
        for i,g in enumerate(GAPS):
            x=np.stack([packet(self.raw,self.clock,"clean","Wave",i*4+j)[0][:,:75]for j in range(4)],1)
            for route in ("space","time"):
                seen=[0,0,0]
                def decision(obs,t,gap,p,j):
                    assert p==route and gap==g
                    a=self.actions
                    h=self.actions//2 if route=="space"else self.actions%2
                    rows=self.rows if j<0 else self.rows[h==j]
                    np.testing.assert_array_equal(obs,branch(x,g,p,j)[rows])
                    seen[j+1]=obs.shape[1]
                    return h if j<0 else (a[rows]%2 if p=="space"else a[rows]//2)
                ledger=Ledger(g,self.raw,self.clock)
                r=ledger.run(decision,route)
                self.assertEqual(seen,[18,50,50]if route=="space"else[18,27,27])
                np.testing.assert_array_equal(r.paid,np.full(self.n,75))
                np.testing.assert_array_equal(r.action,self.actions)
                np.testing.assert_array_equal(r.values,x[self.rows,self.actions])
                with self.assertRaises(ValueError):ledger.run(decision,route)

    def test_unpaid(self):
        top,paths=tree(14)
        a=Ledger(14,self.raw,self.clock)
        a.buy(self.rows,top)
        with self.assertRaises(ValueError):a.buy(self.rows,top)
        with self.assertRaises(ValueError):a.seen(self.rows,paths["space"][0][1])
        with self.assertRaises(ValueError):
            Ledger(4,self.raw,self.clock).run(lambda *a:np.full(self.n,2),"space")

    def test_ignore_unseen(self):
        def decision(v,t,g,r,i):
            return (v[:,-1]>v[:,0]).astype(int)
        for r in ("time","space"):
            ledger=Ledger(8,self.raw,self.clock)
            one=ledger.run(decision,r)
            altered=np.where(ledger.paid.reshape(self.raw.shape),self.raw,np.nan)
            b=Ledger(8,altered,self.clock).run(decision,r)
            np.testing.assert_array_equal(one.action,b.action)
            np.testing.assert_array_equal(one.values,b.values)

    def test_analytic(self):
        n=self.n
        x=np.stack([packet(self.raw,self.clock,"clean","Wave",j)[0][:,:75]for j in range(4)],1)
        f={}
        for r in ("time","space"):
            for j in (-1,0,1):
                z=branch(x,4,r,j)
                value,u=feature(z,self.clock,4,r,j)
                negate,size=feature(-z,self.clock,4,r,j)
                np.testing.assert_allclose(value,negate)
                np.testing.assert_allclose(u,size)
                f[-1 if j<0 else (r,j)]=(value,u)
        for expected in range(4):
            losses=np.ones((n,4))
            losses[:,expected]=0.
            for route in ("direct","time","space"):
                obj=learn(f,losses,self.rows%4,np.ones(n),"simple",route)
                env=Ledger(4,self.raw,self.clock)
                result=env.run(obj,"time"if route=="time"else "space")
                np.testing.assert_array_equal(result.action,np.full(n,expected))
