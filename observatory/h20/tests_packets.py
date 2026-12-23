"""No hidden or future observations enter choices or reader normalization."""
from pathlib import Path
import unittest
import numpy as np
import torch
from . import gauge,packets as P,stream as S,utility as U

class TestPackets(unittest.TestCase):
    def test_all(self):
        P.check()
        self.assertEqual(len(P.masks()),64)
        self.assertTrue(np.all(P.masks().sum(1)==75))
        self.assertTrue(np.all(P.masks()[:,P.SHARED]))
        for k in range(0,64,9):
            target=P.masks()[k]
            self.assertEqual(target.sum(),75)

    def test_policy(self):
        rng=np.random.default_rng(45)
        batch=81
        def data():
            x=rng.standard_normal((batch,S.N))
            y=rng.standard_normal((batch,P.K,P.K))
            return x,y,np.ones(batch)
        d=data()
        v=data()
        x=data()[0]
        model=U.Value(None,view="stats").fit(d,v)
        for rule in ("adapt","greedy","static","open","binary"):
            model.rule=rule
            arm=P.deploy(x,model)["arm"]
            # Change every unacquired candidate, including those not read
            # at the first decision but reachable under another branch.
            q=np.where(P.masks()[arm],x,1.e5*rng.standard_normal(x.shape))
            self.assertTrue(np.array_equal(P.deploy(q,model)["arm"],arm))
            mask=np.broadcast_to(np.isin(np.arange(S.N),P.SHARED),x.shape)
            a=model.first(np.where(mask,x,np.nan))[0]
            self.assertTrue(np.array_equal(a,arm//P.K))
            if rule=="binary":self.assertTrue(set(arm)<={0,9})

    def test_reader(self):
        torch.manual_seed(462)
        x=torch.randn(64,S.N)
        q=torch.from_numpy(P.masks())
        z=torch.where(q,x,torch.nan)
        for name in ("pace-direct","pace-phase","absolute-rigid","floor-direct"):
            m=gauge.Joint(name)
            y=m(x,q)
            torch.testing.assert_close(m(z,q),y,rtol=0,atol=0)
            torch.testing.assert_close(m(z*2,q),y*2,rtol=1.e-6,atol=1.e-6)
            if not name.startswith("absolute"):
                torch.testing.assert_close(m(z+1.,q),y,rtol=1.e-5,atol=2.e-6)
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters() if p.grad is not None))
