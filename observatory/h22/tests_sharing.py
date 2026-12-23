import unittest
import torch
from . import sharing as A,bank as B,compare as C
from ..h15.source import norm

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(796861)
        x=torch.randn(16,128,75)
        v=torch.randn(16,128,500)
        cls.data=dict(fit=list(zip(x,v[:,:,B.CENTER])),aux={i:v[i]for i in range(6,16)})

    def test_direct_sum(self):
        # The reference Gram matrix includes contrasts with both signs.
        # Opposite maps must transmit minus signs, including dense fields.
        torch.manual_seed(556)
        full=torch.randn(10,76,500,dtype=torch.float64)
        full[0]=-full[1]
        a=torch.cat([full[:6],full])[:,:,B.CENTER]
        u=torch.randn(106,75,dtype=a.dtype)
        t,v,p=A.gram(u.T@u,a,full)
        for mat in (t,v,p):
            torch.testing.assert_close(mat,mat.T)
            self.assertGreater(torch.linalg.eigvalsh(mat).min().item(),-1.e-8)
            self.assertAlmostEqual(float(mat[0,1]),-1.)
        self.assertAlmostEqual(float(v[6,7]),-1.)
        self.assertAlmostEqual(float(v[0,6]),2.**(-.5))

    def test_equal(self):
        z=norm(torch.randn(32,75))[0]
        for mode in B.MODES:
            torch.manual_seed(591109)
            m=C.build("MuteShare",mode,self.data,32,8,2)
            torch.manual_seed(591109)
            u=C.build("NoForce",mode,self.data,32,8,2)
            for t,v in ((m.encoder,u.encoder),(m.out,u.out),(m.decision,u.decision)):
                for i,j in zip(t.parameters(),v.parameters()):torch.testing.assert_close(i,j)
            torch.testing.assert_close(m.read(z),u.carrier(z)[0],atol=1.e-5,rtol=.0002)

    def test_every_variant(self):
        z=norm(torch.randn(64,75))[0]
        y=torch.randn(64,517)
        for key in A.RULES:
            m=C.build(key,"Twelve",self.data,32,8,2)
            cost=A.objective(m,z,y,40)
            cost.backward()
            self.assertTrue(torch.isfinite(cost))
            for name,p in m.named_parameters():
                self.assertIsNotNone(p.grad,(key,name))
                self.assertTrue(torch.isfinite(p.grad).all(),(key,name))
            x,f,r=m.coordinates(z)
            p,a,g,b,q=m.evidence(f)
            for v in (a,b,g/2.):
                unit=v.norm(dim=-1)
                torch.testing.assert_close(unit,torch.ones_like(unit))
            torch.testing.assert_close(m(z[:1]),m(z)[:1],atol=.00002,rtol=.0001)
            self.assertLessEqual(float(q.detach().abs().max()),1.0001)
