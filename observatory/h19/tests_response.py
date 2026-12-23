import unittest
import torch
import numpy as np
from ..h15 import predict
from . import response,evidence,geometry,pairs

class ResponseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(27113)
        self.d=pairs.pair({j:torch.randn(96,20,20)for j in pairs.REQUIRED})

    def test_partition(self):
        for name,p in geometry.PLACES.items():
            q,i,j=evidence.coordinates(p)
            torch.testing.assert_close(q.T@q,torch.eye(74,dtype=q.dtype))
            torch.testing.assert_close(q.sum(0),torch.zeros(74,dtype=q.dtype))
            x=self.d[name]
            self.assertTrue(torch.equal(x[::2,i],x[1::2,j]))
            h=self.d["hidden"].flatten(1)
            C=evidence.blocks(p,(x,h))
            a,b,c,d=evidence.conditioned(C)
            torch.testing.assert_close(b+c,a)
            target=C[74:148,148:]
            torch.testing.assert_close(evidence.ridge(C[74:148,74:148],.005)@a,target)
            torch.testing.assert_close(C,evidence.blocks(p,(x*10+2,h*10)),rtol=.001,atol=2.e-6)

    def test_restore(self):
        for k in geometry.PLANS:
            data=dict(fit=[(self.d[k],self.d["y"])],aux={0:self.d["hidden"].flatten(1)})
            x=self.d[k][:8]
            m=response.Response(k,"Joint",data)
            y,p,f=m.decode(*m.encode(x),len(x))
            torch.testing.assert_close(p.mean(1),y)
            torch.testing.assert_close(f[:,m.central],y)
            y.mean().backward()
            self.assertGreater(float(m.mix[-1].weight.grad.abs().max()),0.)
            tag=dict(weights=m.state_dict(),buffers=dict(m.named_buffers()))
            t=response.Response(k,"Joint",dict(fit=[(torch.eye(75),torch.zeros(75,16))]))
            predict.restore(t,tag,"cpu")
            torch.testing.assert_close(t(x),y)
            t.action="no_new"
            self.assertFalse(torch.allclose(t(x),y))

if __name__=="__main__":unittest.main()
