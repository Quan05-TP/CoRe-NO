"""Invariants of signed propagation, invertibility and held-out axes."""
import unittest
from types import SimpleNamespace
import torch
import numpy as np
from . import extension as X, witness as W, bench as L, origin as O
from . import recipe as R, worker
from .test_target import fake
from observatory.h15.source import norm
from observatory.h22 import bank


class Mechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(19291)
        cls.d=fake(128)
        cls.r=X.construct(cls.d,"Extend")

    def test_invertible(self):
        a=SimpleNamespace(**self.r,variant="Extend")
        x=torch.randn(5,500)
        p=torch.randn(5,11).softmax(-1)[:,:10]
        y=X.flow(x,p,a)
        torch.testing.assert_close(X.flow(y,p,a,-1),x)
        torch.testing.assert_close(X.flow(x,p*0.,a),x)
        torch.testing.assert_close(X.flow(x*0.,p,a),x*0.)
        torch.testing.assert_close(X.flow(x*0.-x,p,a),-y)
        torch.testing.assert_close(X.flow(x[:1],p[:1],a),y[:1])
        g=torch.zeros_like(x)
        g[:,a.idx0]=x[:,a.idx0]
        h=X.flow(g,p,a)
        for t in range(4):
            self.assertTrue(torch.any(h[:,getattr(a,f"idx{t}")]!=0))
        b=SimpleNamespace(**self.r,variant="BreakChain")
        self.assertFalse(torch.any(X.flow(g,p,b)[:,b.idx3]!=0))
        self.assertTrue(torch.equal(X.flow(x,p,a)[:,a.idx0],x[:,a.idx0]))
        for j in range(3):
            k=getattr(a,f"link{j}")
            maps=k.view(len(k),10,-1).transpose(0,1)
            self.assertLess(float(torch.linalg.matrix_norm(maps,ord=2).max()),1.25001)

    def test_harmonic(self):
        h,a=X.frames(24)
        t,b=X.frames(16)
        torch.testing.assert_close(h,h.T)
        torch.testing.assert_close(h@h,h)
        torch.testing.assert_close(a@a,a)
        torch.testing.assert_close(h@a,a@h)
        v=torch.randn(120,80,dtype=torch.double)
        u=X.restrict(v,"NoHarmonic")
        w=X.restrict(v,"NoAverage")
        torch.testing.assert_close(h@u@t,u*0.)
        torch.testing.assert_close(a@w@b,w*0.)
        torch.testing.assert_close(X.restrict(v,"Opposite"),2.*u-v)
        x=torch.randn(9,120,dtype=torch.double)
        q=O.time_coordinates(torch.cat([x.view(9,5,24),torch.zeros(9,5,76)],-1))
        torch.testing.assert_close(2.*q.square().sum((1,2)),(x@h).square().sum(1))
        q2=O.time_coordinates(torch.cat([(x@h).view(9,5,24),torch.zeros(9,5,76)],-1))
        torch.testing.assert_close(q2,q)
        torch.testing.assert_close(X.restrict(v,"Rewire").T@X.restrict(v,"Rewire"),v.T@v)

    def test_crossfold(self):
        x=torch.randn(1024,8,dtype=torch.double)
        y=torch.cat([x[:,:2],torch.randn(1024,2,dtype=x.dtype)],1)
        A,B,P=W.transfer(x,y)
        u,Q,V=W.spectrum(A,B)
        torch.testing.assert_close(Q@V,torch.eye(len(A),dtype=x.dtype))
        C=A+torch.eye(len(A),dtype=x.dtype)*.06*A.trace()/len(A)
        torch.testing.assert_close(Q.T@C@Q,torch.eye(len(A),dtype=x.dtype))
        torch.testing.assert_close(Q.T@(A-B)@Q,torch.diag(u))
        self.assertGreater(u[-2].item(),.72)
        self.assertLess(u[1].item(),.14)
        self.assertLessEqual(u.max().item(),1.)
        q=W.test_vectors()
        torch.testing.assert_close(q.T@q,torch.eye(q.shape[1],dtype=q.dtype))
        E=torch.eye(500,dtype=q.dtype)[:,bank.CENTER]
        torch.testing.assert_close(q@(q.T@E),E)

    def test_observable(self):
        self.assertEqual(len(set(L.NEURAL)),len(L.NEURAL))
        for mode in bank.MODES:
            for tag in ("Witness","Extend","NoHarmonic","Naked"):
                m,records,loss=L.build(tag,mode,self.d)
                z,y,counts=L.bundle(records)
                ii=L.S.draw(counts,L.BATCH,torch.Generator().manual_seed(3121),6)
                q=z[ii]
                out=m(q)
                torch.testing.assert_close(m(q[:1]),out[:1],atol=3.e-5,rtol=.0005)
                torch.testing.assert_close(m.read(q)[:,m.central],out)
                if tag=="Naked":
                    v,c,f,p=m.estimate(q)
                    torch.testing.assert_close(v,f)
                value=loss(m,q,y[ii])
                self.assertTrue(value.isfinite())
                value.backward()
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all()for p in m.parameters()))

    def test_solve_basis(self):
        x=torch.randn(46,22,dtype=torch.double)
        y=torch.randn(46,16,dtype=torch.double)
        q=torch.linalg.qr(torch.randn(22,22,dtype=x.dtype))[0]
        r=torch.linalg.qr(torch.randn(16,16,dtype=x.dtype))[0]
        a=X.solve(x,y)
        torch.testing.assert_close(a,q@X.solve(x@q,y@r)@r.T)
        torch.testing.assert_close(a,X.solve(-2.*x,-2.*y))


if __name__=="__main__":unittest.main()
