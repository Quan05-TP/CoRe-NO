import unittest
import torch
from .auxiliary import READOUT,CHOOSER,Latent,PolicyControl
from .budget import common_loss
from .geometry import PRIMARY
from .source import draw,pack


class Controls(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1347)
        self.rows=torch.cat([pack(l,*draw(l,4,2,i+44))for i,l in enumerate(PRIMARY)])

    def test_teacher(self):
        left,right=[Latent(k)for k in READOUT]
        right.load_state_dict(left.state_dict())
        x=self.rows[:,:77]
        a,b=left(x),right(x)
        self.assertTrue(torch.equal(a,b))
        flip=x.clone()
        flip[:,:75].neg_()
        torch.testing.assert_close(left(flip),-a)
        q=self.rows[:,77:].view(-1,3,16)
        local=q[:,None].expand(-1,8,-1,-1).gather(3,left.front_order[None,:,None].expand(len(q),-1,3,-1))
        torch.testing.assert_close(left.public.undo(local),q[:,None].expand_as(local))
        common_loss(left,self.rows).backward()
        common_loss(right,self.rows).backward()
        self.assertGreater(float(left.teacher[0].weight.grad.abs().max()),0.)
        self.assertEqual(float(right.teacher[0].weight.grad.abs().max()),0.)

    def test_extra_reference(self):
        import numpy as np
        from .supplement_check import combine,compare_supplement,ACTIONS
        from . import protocol as p
        rng=np.random.default_rng(5323)
        n=40
        y=rng.normal(size=(n,16))
        idx=np.column_stack([np.zeros(n),np.arange(n)]).astype(int)
        pred={k:np.zeros((99,n,16))for k in READOUT}
        order=np.zeros((4,6,n),dtype="u1")
        paid=np.broadcast_to(y,(6,45,n,16))
        q=combine(y,idx,"Planet",pred,order,paid)
        self.assertEqual(q["unit"].shape,(2,10,40,3))
        self.assertFalse(q["action"].any())
        data=np.ones((6,44,len(ACTIONS),3))
        data[:,:,ACTIONS.index("Endpoint")]=.9
        out=compare_supplement(data,ACTIONS,p.DECISION,tuple(
            q for q in p.POLICIES if q!=p.DECISION),CHOOSER)
        a=out["comparisons"][p.DECISION]
        self.assertGreater(a["original"]["full"]["point"],-1.e-6)
        self.assertLess(a["augmented"]["full"]["point"],-10.)

    def test_additive_limit(self):
        a=torch.randn(48,3105)
        a[:,0]=torch.arange(48)%6
        a[:,-47:]=torch.rand(48,47)+1.
        for name in CHOOSER:
            k=PolicyControl(name)
            q=k(a[:,0].long(),a[:,1:-47])
            self.assertEqual(q.shape,(48,45))
            if name=="Endpoint":
                # Scores for (0,1)+(2,3) and (0,2)+(1,3) both sum the
                # scores for the same four sites. No pair interactions.
                from .geometry import PAIRS
                idx=[PAIRS.index(k)for k in ((0,1),(2,3),(0,2),(1,3))]
                torch.testing.assert_close(q[:,idx[:2]].sum(1),q[:,idx[2:]].sum(1))
            cost=k.loss(a)
            cost.backward()
            self.assertTrue(torch.isfinite(cost))
            self.assertGreater(float(k.global_net[0].weight.grad.abs().max()),0.)


if __name__=="__main__":unittest.main()
