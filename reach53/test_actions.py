"""Exercise the information cut and counterfactual targets before any reserve run."""
import unittest

import torch
from .actions import (paired_labels, fixed, choices, read_all, POLICY, Paired,
                      counterfactual_law, decode, assess)
from .geometry import ACTIVE
from .decision import Design
from .utility import shared, cost, expand_packet
from .source import INDEX


class Trace(torch.nn.Module):
    def forward(self,x):
        u=x[:,74]-x[:,49]
        return u[:,None,None].expand(-1,1,16)


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(815)
        torch.set_num_threads(1)
        cls.design=Design()
        cls.obs=torch.randn(5,3,33)
        cls.clock=torch.ones(5,1)
        cls.y=torch.randn(5,1,16)

    def test_blind(self):
        for i,l in enumerate(ACTIVE):
            held=self.obs.clone()
            held[:,:,23:]=float("nan")
            x=shared(self.obs,self.clock,l)
            q=shared(held,self.clock,l)
            self.assertTrue(torch.equal(x,q))
            info=counterfactual_law(self.design,q)
            self.assertTrue(torch.isfinite(info).all())
            self.assertEqual(info.shape,(5,3057))
            g,u,s,v=decode(info)
            self.assertEqual(g.shape,(5,222))
            self.assertEqual(u.shape,(5,45,61))
            self.assertTrue((g[:,116]==l.step).all())
            a=Paired("NoSignal")
            z=a(x[:,69].long(),info)
            torch.testing.assert_close(z,z[:1].expand_as(z))

    def test_paid(self):
        obs=self.obs
        source=[(l,(obs,self.y,self.clock))for l in ACTIVE]
        data=paired_labels(Trace(),self.design,source,device="cpu",chunk=4)
        self.assertEqual(data.shape,(30,3105))
        for j,l in enumerate(ACTIVE):
            p=expand_packet(obs,self.clock,l)
            for a in (0,17,44):
                torch.testing.assert_close(p[:,a,:75],obs[:,:,list(l.ids(a))].flatten(1))
                self.assertTrue((p[:,a,75]==INDEX[l,a]).all())
                actual=cost(Trace()(p[:,a])[:,0],self.y[:,0])
                torch.testing.assert_close(data[5*j:5*j+5,-47+a],actual)
        models={m:Paired(m)for m in POLICY}
        solution=assess(data,fixed(data),models)
        for m,net in models.items():
            loss=net.loss(data)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None for p in net.parameters()))
            self.assertGreaterEqual(solution[m],solution["Privileged"])
        self.assertLessEqual(solution["Fixed"],solution["Uniform"])

    def test_indexing(self):
        signal=torch.arange(3*11*128*128).view(3,11,128,128).float()
        for l in ACTIVE:
            x,y,t=read_all(signal,l,2,5768)
            self.assertEqual(x.shape,(6,3,33))
            self.assertEqual(t.shape,(6,1))
            torch.testing.assert_close(y,torch.full((6,1,16),16384.))


if __name__=="__main__":unittest.main()
