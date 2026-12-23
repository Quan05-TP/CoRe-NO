"""Exact contrast likelihood, overlap, gradient and batch-isolation tests."""
import unittest
import numpy as np
import torch
from observatory.h22 import bank
from . import evidence as E, dual as D
from .test_transport import fake


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_frames(self):
        for mode in bank.MODES:
            plan=bank.geometry(mode)[0]
            blocks=E.frames(plan)
            q=np.column_stack(blocks)
            np.testing.assert_allclose(q@q.T,np.eye(75)-1./75,rtol=0,atol=8.e-12)
            x,y,t=plan.T
            for rank in [0,1]:
                side=np.stack([x<5,x>=15,y<5,y>=15],1)
                level=(side@np.arange(4) if rank==0 else 2.*x+y)
                centered=level-level.mean()
                proj=np.column_stack(blocks[:rank+1])
                np.testing.assert_allclose(centered,centered@proj@proj.T,atol=1.e-10)
            t=np.array(t,dtype=float)
            np.testing.assert_allclose(t@blocks[-1],0.,atol=1.e-10)

    def test_determinant(self):
        gen=torch.Generator().manual_seed(333)
        x=torch.randn(9,74,generator=gen,dtype=torch.double)
        for mode in bank.MODES:
            lengths=[a.shape[1]for a in E.frames(bank.geometry(mode)[0])]
            r=torch.randn(74,74,generator=gen,dtype=torch.double)
            C=r.T@r+torch.eye(74,dtype=r.dtype)
            for separate in [False,True]:
                A,f=E.decompose(C,lengths,separate)
                if separate:
                    old=C
                    C=0.*old
                    for b in np.split(np.arange(74),np.cumsum(lengths[:-1])):
                        C[b[:,None],b]=old[b[:,None],b]
                torch.testing.assert_close(f.sum(),torch.linalg.slogdet(C)[1])
                torch.testing.assert_close(((x@A)**2).sum(1),((x@torch.linalg.inv(C))*x).sum(1))
                for i in np.cumsum(lengths[:-1]):
                    torch.testing.assert_close(A[i:,:i],torch.zeros_like(A[i:,:i]))

    def test_dual(self):
        m=torch.rand(16,16,dtype=torch.double)
        m=m/m.sum(0)
        u,s,v=torch.linalg.svd(m)
        for e in [.0001,.045,1.]:
            A=D.factor(m,e)
            G=(A@m).T@(A@m)
            torch.testing.assert_close(G,v.T@(s.square()/(s.square()+e))[:,None].mul(v))
        m=torch.ones_like(m)/16.
        A=D.factor(m)
        torch.testing.assert_close((A@m).var(1),torch.zeros(16,dtype=m.dtype),atol=1.e-15,rtol=0.)

    def test_forward(self):
        torch.manual_seed(846)
        for mode in bank.MODES:
            for kind in D.RULES:
                net=D.Dual(mode,fake(mode),kind,48,12,2)
                z=torch.randn(16,75)
                y=torch.randn(16,517)
                a=net(z)
                b,c=net.certify(z)
                torch.testing.assert_close(a,b[:,net.central])
                torch.testing.assert_close(net(z[0:1]),a[:1],atol=2.e-5,rtol=1.e-4)
                self.assertEqual(c.shape,(16,8))
                # The head observes detached features. Direct certificate
                # training must not backpropagate into the predictor.
                c.sum().backward()
                self.assertTrue(all(p.grad is None or k.startswith("risk.") for k,p in net.named_parameters()))
                net.zero_grad(set_to_none=True)
                cost=D.loss(net,z,y,10)
                cost.backward()
                self.assertTrue(cost.isfinite() and cost>=0.)
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in net.parameters()))
                q,phase,free=E.beliefs(z,net)
                torch.testing.assert_close(q.sum(1),torch.ones(16))
                torch.testing.assert_close(net.confusion.sum(0),torch.ones(16))
                torch.testing.assert_close(E.beliefs(-z,net)[0],q)
                torch.testing.assert_close((net.metric.T@net.diag@net.metric).trace(),torch.tensor(1.))


if __name__=="__main__":unittest.main()
