import unittest
import torch
from .geometry import ACTIVE, PAIRS
from .innovation import Innovation, solve, labels
from .utility import shared
from .decision import common_features


class UpdateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(337)
        self.policy=Innovation(d=32,rank=12).eval()

    def test_solve_and_reverse(self):
        a=torch.randn(4,45,6,9,dtype=torch.float64,requires_grad=True)
        A=a@a.transpose(-1,-2)+.2*torch.eye(6,dtype=a.dtype)
        c=torch.randn(4,45,6,16,dtype=a.dtype)
        sol,pivots=solve(A,c)
        exact=torch.linalg.solve(A,c)
        self.assertGreater(float(pivots.min()),0.)
        torch.testing.assert_close(sol,exact,rtol=1.e-9,atol=1.e-9)
        g=torch.autograd.grad(sol.sum(),a,retain_graph=True)[0]
        r=torch.autograd.grad(exact.sum(),a)[0]
        torch.testing.assert_close(g,r,rtol=1.e-9,atol=1.e-9)

    @torch.no_grad()
    def test_only_requested_values(self):
        n=len(PAIRS)
        o=torch.randn(n,3,33)
        act=torch.arange(n)
        idx=(torch.tensor(PAIRS)+23)[:,None,:].expand(-1,3,-1)
        stamp=torch.ones(n,1)*.8
        y=torch.randn(n,1,16)
        for l in ACTIVE:
            q=shared(o,stamp,l)
            z,_=labels(o,y,q)
            pred=self.policy.evaluate_all(q,z)[0]
            chosen=pred[act,act]
            _,_,rate,unit=common_features(q)
            val,var,before,drop=self.policy.choose(q)
            self.assertGreaterEqual(float(val.min()),-1.e-5)
            self.assertLessEqual(float((drop-before[:,None]).max()),1.e-5)
            self.assertGreaterEqual(float(var.min()),0.)
            supplementary=o.gather(2,idx)
            expected=self.policy.purchased(q,act,supplementary)
            torch.testing.assert_close(chosen*unit*rate,expected)
            masked=o.clone()
            masked[:,:,23:]=float("nan")
            # Changing every unbought reading must leave both calls invariant.
            q2=shared(masked,stamp,l)
            torch.testing.assert_close(val,self.policy.choose(q2)[0])
            masked.scatter_(2,idx,supplementary)
            torch.testing.assert_close(expected,self.policy.purchased(q2,act,masked.gather(2,idx)))

    def test_flat_exterior(self):
        o=torch.randn(7,3,33)
        o[:,:,:23]=0.
        y=torch.randn(7,1,16)
        q=shared(o,torch.ones(7,1),ACTIVE[0])
        z,target=labels(o,y,q)
        loss=self.policy.loss(q,z,target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(v.grad).all()for v in self.policy.parameters()
                            if v.grad is not None))


if __name__=="__main__":
    unittest.main()
