import torch
import unittest
from . import pencil as P,advance as A,sequence,losses
from ..h15 import fit

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8491)
    def test_contraction(self):
        g=torch.randn(354,18)
        y=g.roll(1,1)*1.5+.1*torch.randn_like(g)
        m=P.advance_map(g,y)
        torch.testing.assert_close(torch.linalg.svdvals(m),torch.ones(18),atol=1.e-5,rtol=1.e-5)
        self.assertGreater(float((g@m*g.roll(1,1)).mean()),.8)
    def test_observable(self):
        n=1600
        a=torch.randn(n,75)
        b=torch.randn(n,100)*.1
        b[:,0]=.4*torch.randn(n)
        b[:,1]=.26*a[:,0]
        z=torch.cat([a,b],1).double()
        C=z.mT@z/n
        u,_=P.recover(C[None],C[:75,:75],1)
        v,_=P.recover(C[None],C[:75,:75],1,"Energy")
        self.assertEqual(int(u.abs().argmax()),1)
        self.assertEqual(int(v.abs().argmax()),0)

    def test_complex(self):
        x=sequence.pair({k:torch.randn(25,20,20)for k in sequence.REQUIRED})
        for plan in ("FourHybrid","Thermal1Now"):
            data={"fit":[(x[plan],x["y"])],"aux":{0:x["hidden"].flatten(1)}}
            m=P.build(plan,"Response",data)
            U=m.advance.basis
            torch.testing.assert_close(U.T@U,torch.eye(48),atol=.00002,rtol=.0001)
            z,s=A.ascent.norm(x[plan])
            y=losses.dense_rows(data,1)[0][1]/s
            L=losses.learn(m,z,y,len(y),len(y))
            L.backward()
            self.assertTrue(m.advance.mix.grad.norm()>0)
            self.assertLess(float(torch.linalg.svdvals(m.advance.propagator().detach()).max()),1.00001)
            snapshot=dict(weights=fit.state(m),buffers=dict(m.named_buffers()))
            rebuilt=P.build(plan,"Response",{"fit":[(torch.eye(75),torch.zeros(75,16))]})
            from ..h15 import predict
            pred=predict.restore(rebuilt,snapshot,"cpu")
            torch.testing.assert_close(m(z),pred(z))
