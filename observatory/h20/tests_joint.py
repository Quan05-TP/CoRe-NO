import unittest
import numpy as np
import torch
from . import joint as J,stream as S,packets as P
from ..h18 import causal

class TestJoint(unittest.TestCase):
    def test_product(self):
        # A mixture of opposite waves has zero mean field, perfect relative
        # phase and nonzero cross-time products.
        rng=np.random.default_rng(6453)
        a=rng.standard_normal((4,3,5,10,10))
        f=torch.tensor(a).reshape(4,3,5,100)
        tr=J.geometry()[0].double()
        phase,gram=J.gram(f,tr)
        x=causal.phasors(causal.fronts(a[:,:,-4:]))
        ref=np.einsum("bmdit,bmdjt->bdij",x,x.conj())/4.
        np.testing.assert_allclose(phase.view(4,4,5,5,2).numpy(),np.stack((ref.real,ref.imag),-1),atol=1.e-12)
        h=gram.view(4,30,30)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(h).min()),-1.e-12)
        p,q=J.gram(-f,tr)
        torch.testing.assert_close(p,phase)
        torch.testing.assert_close(q,gram)
        for pred in J.gram((f-f)*.5,tr):self.assertEqual(pred.abs().max(),0.)

    def test_rotation(self):
        torch.manual_seed(127)
        x=torch.randn(12,3,5,100,dtype=torch.double)
        z=torch.linalg.qr(torch.randn(3,3,dtype=torch.double)).Q
        a=torch.rand(12,1,dtype=torch.double).clamp_min(.01)
        t=J.geometry()[0].double()
        v=J.gram(J.normalize(x,a),t)
        b=torch.einsum("lm,nmij->nlij",z,x)
        w=J.gram(J.normalize(b,a),t)
        for r,s in zip(v,w):torch.testing.assert_close(r,s,rtol=1.e-12,atol=1.e-12)

    def test_first_moment(self):
        torch.manual_seed(345)
        x=torch.randn(24,S.N)
        q=torch.from_numpy(P.masks()[:len(x)])
        y=torch.randn(len(x),S.Y)
        for name in ("Full-pace-phase","First-pace-direct","Scale-pace-rigid","Point-pace-phase"):
            model=J.Moment(name)
            mu=model(x,q)
            f,a=model.predict(torch.where(q,x,torch.nan),q)
            torch.testing.assert_close(f[:,0,model.center],mu,atol=2.e-6,rtol=1.e-5)
            t=torch.randn(12,500)
            t[:,model.center]=y[-12:]
            loss=J.risk(model,torch.column_stack((x,y)),q,12,t)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in model.parameters()if p.grad is not None))
            if name.startswith("Full"):self.assertGreater(float(model.extra.weight.grad.norm()),1.e-7)
            if name.startswith("First"):self.assertEqual(float(model.extra.weight.grad.norm()),0.)
