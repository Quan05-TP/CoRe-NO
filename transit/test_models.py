"""Data-free falsification checks for H9 operators."""
import unittest
from pathlib import Path
import numpy as np
import torch
from evolve import panel
from subspace import physical
from . import infer,model,relay,inverse,score,train


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(213)
        self.z=torch.randn(4,5,15)
        self.x=torch.zeros(4,5,20,20)
        self.x[:,:,panel.MASK]=self.z

    def test_causal_probes(self):
        for m in (model,relay,inverse):
            f=m.build("Flow",panel.MASK).eval()
            z=self.z.clone()
            z[:,3:]=torch.randn_like(z[:,3:])*5
            p,g,u,a,b,_=f.transport(self.z,True)
            q,h,_,c,d,_=f.transport(z,True)
            for t,w in ((p,q),(a,c),(b,d)):
                torch.testing.assert_close(t,w,atol=1.e-7,rtol=1.e-6)
            self.assertGreater(float((g-h).norm()),.1)
            self.assertTrue((u>=0).all() and (u<1.00001).all())
            torch.testing.assert_close(p,f.transport(self.z*2.-.3,True)[0],atol=5.e-5,rtol=1.e-4)

    def test_seed_zero_and_exterior_only(self):
        y=physical.predict(self.x.numpy())["SpectralProbe"]
        for m in (model,relay,inverse):
            f=m.build("Flow",panel.MASK).eval()
            with torch.no_grad():
                np.testing.assert_allclose(f(self.x).numpy(),y,atol=1.e-6)
                list(f.parameters())[-1].fill_(.5)
                q=self.x.clone()
                q[:,:,~panel.MASK]=float('nan')
                v=f(q)
                self.assertTrue(torch.isfinite(v).all())
                torch.testing.assert_close(v[:1],f(self.x[:1]),atol=1.e-5,rtol=1.e-5)
                self.assertGreater(float((v-torch.tensor(y)).abs().max()),1.e-5)
            f.train()
            loss=train.loss(f(self.x),torch.randn(4,2,100))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in f.parameters() if p.grad is not None))

    def test_stencil_composition_and_boundary(self):
        f=relay.build("Flow",panel.MASK)
        packet=torch.zeros(1,6,256)
        packet[:,:,7*16+5]=1.
        w=torch.zeros(1,6,9)
        w[:,:,5]=1.
        hops=f.step(f.step(packet,w,0),w,0)
        torch.testing.assert_close(hops,f.step(packet,w,1))
        self.assertEqual(hops[0,0,7*16+7],1.)
        packet.zero_()
        packet[:,:,15]=1.
        self.assertEqual(f.step(packet,w,0).sum(),0.)

    def test_inverse_and_nullspace(self):
        h=torch.randn(3,60,32,dtype=torch.float64)*.3
        d=torch.randn(3,100,32,dtype=torch.float64)
        v=torch.randn(3,60,dtype=torch.float64)
        p,r=inverse.solve(h,d,v)
        ht=h.transpose(1,2)
        mat=ht@h+.6*torch.eye(32,dtype=h.dtype)
        g=torch.linalg.solve(mat,ht)
        torch.testing.assert_close(p,(d@g@v[:,:,None]).squeeze(2),atol=1.e-7,rtol=1.e-6)
        exact=((d@g@h)*d).sum(2)/d.square().sum(2)
        torch.testing.assert_close(r,exact,atol=1.e-7,rtol=1.e-6)
        h[:,:,-1]=0.
        d[:,:,:-1]=0.
        p,r=inverse.solve(h,d,v)
        self.assertEqual(float(p.abs().sum()+r.sum()),0.)

    def test_complex_propagation(self):
        a,b,theta=torch.randn(3,6)
        angle=theta.cos(),theta.sin()
        u=model.advance(a,b,*angle)
        v=model.advance(*u,*angle)
        w=model.advance(a,b,(2*theta).cos(),(2*theta).sin())
        torch.testing.assert_close(v,w)

    def test_exact_positive_control(self):
        from . import positive
        for case in ("wave","advection"):
            q,mu,sd,y,r=positive.panel_data(case,n=8)
            self.assertEqual(q.shape,(8,5,20,20))
            np.testing.assert_allclose(y,r,atol=1.e-9)

    def test_inventory(self):
        self.assertEqual(len(set(infer.DEPLOYED)),169)
        self.assertEqual(len(infer.HISTORY),135)
        self.assertEqual(len(infer.ALL),186)
        self.assertEqual(len(list(infer.groups(Path(".")))),140)
        for a in infer.PRIMARY:
            refs=score.controls(a)
            self.assertEqual(len(refs["full"]),168)
            self.assertTrue({a,*infer.EXTRA}.isdisjoint(refs["full"]))
            self.assertTrue(set(refs["matched"])<=set(infer.CURRENT))
            self.assertTrue(all(set(v)<=set(infer.ALL) for v in refs.values()))


if __name__=="__main__":
    unittest.main()
