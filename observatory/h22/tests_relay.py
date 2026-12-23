import unittest
import numpy as np
import torch
from . import relay as A,compare as C,bank as B,diagnose as D
from ..h15.source import norm

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(592621)
        a=torch.randn(16,160,75)
        y=torch.randn(16,160,500)
        cls.data=dict(fit=list(zip(a,y[:,:,B.CENTER])),aux={j:y[j]for j in range(6,16)})

    def test_projections(self):
        loc=A.apertures("cpu")
        self.assertEqual(loc.shape,(16,5))
        a,b=A.regions("cpu")
        torch.testing.assert_close(a.sum(0),a.new_ones(5))
        torch.testing.assert_close(b.sum(0),a.new_ones(5))
        for i in range(5):
            self.assertEqual(int(b[:,i].count_nonzero()),36-8*i)
            self.assertEqual(int(a[:,i].count_nonzero()),(10-2*i)**2)

    def test_gradient(self):
        n=75
        x=torch.randn(n,n,dtype=torch.float64)
        H=torch.eye(n,dtype=x.dtype)-1./n
        C=H@x.T@x@H/n+.01*torch.eye(n,dtype=x.dtype)
        J=H@torch.randn(n,500,dtype=x.dtype)
        K=A.filters(C,J,"Relay")
        ones=torch.ones(n,dtype=x.dtype)
        torch.testing.assert_close(K@ones,ones.new_zeros((4,n)))
        torch.testing.assert_close(ones@K,ones.new_zeros((4,n)))
        Z=(torch.randn(13,n,dtype=x.dtype)@H).requires_grad_()
        g=torch.linalg.solve(C,Z.T).T
        cs=torch.linalg.inv(C)
        for i,T in enumerate(A.operators(J.view(n,5,100),"Relay")):
            val=(g@T*g).sum()*.5
            true=torch.autograd.grad(val,Z,retain_graph=True)[0]@C
            obs=Z@K[i]
            torch.testing.assert_close(obs/obs.norm(),true/true.norm(),atol=1.e-10,rtol=1.e-8)
            self.assertAlmostEqual(float((K[i]*(C@K[i])).sum()/75),1.,places=8)
        # Reversing the quadrature sign negates the lag but preserves energy.
        W=J.reshape(75,5,100)
        a=A.operators(W,"Relay")
        b=A.operators(W[:,[0,1,4,3,2]],"Relay")
        torch.testing.assert_close(a[0],b[0])
        torch.testing.assert_close(a[1],-b[1])

    def test_training(self):
        z=norm(torch.randn(64,75))[0]
        for arm in ("Relay","FalseRelay","OnlyPhase","OnlyScale","MuteRelay","Crest","NoDepth"):
            m=C.build(arm,"Twelve",self.data,32,8,2)
            loss=A.objective(m,z,torch.randn(64,517),40)
            loss.backward()
            for k,p in m.named_parameters():
                self.assertIsNotNone(p.grad,k)
                self.assertTrue(torch.isfinite(p.grad).all(),k)
            u,q=m.decode_state(z)
            self.assertEqual(u.shape,(64,500))
            self.assertEqual(q.shape,(64,10,4))
            torch.testing.assert_close(q.sum(1),q.new_ones((64,4)))
            torch.testing.assert_close(m(z),u[:,m.central])

    def test_phase(self):
        rng=np.random.default_rng(961374)
        a=rng.normal(size=(76,500))
        for b,s in ((a,1.),(-a,-1.)):
            v=D.increment(a,b)
            for k in ("all","texture"):
                for q in v[k]["single"]:self.assertAlmostEqual(q[0],s,places=9)
                for q in v[k]["pair"]:self.assertAlmostEqual(q[0],1.,places=9)

    def test_diagnostic(self):
        x,y=self.data["fit"][6]
        model=A.Relay("Twelve",self.data,h=32,k=8,depth=2)
        d=D.historical(model,{"a":(x,y)},{"a":self.data["aux"][6].numpy()},"Twelve")
        self.assertEqual(len(d["a"]["phase"]["texture"]["pair"]),10)
