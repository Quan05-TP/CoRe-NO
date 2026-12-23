"""Verify observation-space correction without ever relying on a hidden target."""
import unittest
import torch
from ..h15.source import rms,norm
from ..h15 import reader
from . import boundary as B,advance as A,sequence,losses

class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(984)
        torch.set_num_threads(1)
        self.d=sequence.pair({k:torch.randn(17,20,20)for k in sequence.REQUIRED})

    def test_polynomial(self):
        x=torch.randn(15,23,dtype=torch.double)
        gram=x.T@x
        eye=torch.eye(23,dtype=x.dtype)
        for steps in (0,2,5,10):
            delta=.003
            v=B.gain(gram,eye,delta,steps)
            b=gram+delta*eye
            expected=eye-torch.linalg.matrix_power(eye-b/b.trace(),2**steps)
            torch.testing.assert_close(b@v,expected)
            eig=torch.linalg.eigvalsh(gram@v)
            self.assertLess(float(eig.max()),1.)
            self.assertGreaterEqual(float(eig.min()),-1.e-8)

    def test_rim(self):
        for name,k in (("FourHybrid",16),("Thermal1Now",12)):
            x=self.d[name]
            field=self.d["hidden"]
            d=dict(fit=[(x,self.d["y"])],aux={0:field.flatten(1)})
            z,s=norm(x)
            plan=reader.geometry(name)
            for kind in ("Joint","Exact","Off","Flat","Reverse","Separate","Scramble"):
                model=B.build(name,kind,d)
                truth,before,after,w=model.trace(z)
                self.assertEqual(truth.shape[1],k)
                if kind=="Off":torch.testing.assert_close(before,after)
                elif kind=="Reverse":self.assertTrue((rms(truth-after)>=rms(truth-before)-1.e-6).all())
                else:self.assertTrue((rms(truth-after)<=rms(truth-before)+1.e-6).all())
                pred,b,full=model.decode(*model.encode(z),len(z))
                torch.testing.assert_close(full[:,model.central],pred)
                torch.testing.assert_close(model(z[:2]),pred[:2])
                (_,a),=losses.dense_rows(d,1)
                v=losses.learn(model,z,a/s,len(x),len(x),"Consistency")
                v.backward()
                self.assertTrue(bool(torch.isfinite(v)))
                self.assertTrue(all(torch.isfinite(p.grad).all()for p in model.parameters()if p.grad is not None))
                if kind=="Joint":
                    self.assertGreater(abs(float(model.advance.ridge.grad)),0.)
                    self.assertGreater(float(model.advance.feedback.weight.grad.abs().max()),0.)
            # Flattened station coordinates align under the shared transforms.
            delta,ring,core=B.stations(plan,reader.group(name))
            for u in range(k):
                a=plan[delta[:,u].argmax()]
                b=plan[delta[:,u].argmin()]
                self.assertEqual(list(a-b),[0,0,1])
                self.assertEqual(int(ring[0,u]),int(12*(a[0]-4)+a[1]-4))

    def test_centers(self):
        for plan in ("FourHybrid","Thermal1Now"):
            p=B.Port(18,14,"Joint",reader.geometry(plan),reader.group(plan))
            torch.testing.assert_close(p.table()[:,p.core],p.dictionary())
