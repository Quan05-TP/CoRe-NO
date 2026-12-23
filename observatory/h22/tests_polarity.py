import unittest
import torch
from . import polarity as A,bank as B,compare as C
from ..h15.source import norm

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(9321)
        x=torch.randn(16,160,75)
        v=torch.randn(16,160,500)
        cls.data=dict(fit=list(zip(x,v[:,:,B.CENTER])),aux={i:v[i]for i in range(6,16)})

    def test_sign(self):
        u=torch.rand(24,16).softmax(1)
        w=torch.randn(24,16)
        b=torch.stack([w,-w],2).softmax(2)
        mean=((b[:,:,0]-b[:,:,1])*u).sum(1,keepdim=True)
        torch.testing.assert_close(A.posterior(w,u),mean)
        torch.testing.assert_close(A.posterior(-w,u),-mean)
        a=torch.randn(24,16)
        c=torch.randn(24,16)
        odd,even=A.quotient(a,c)
        torch.testing.assert_close(A.link(odd,even,mean),(.5+.5*mean)*a-(.5-.5*mean)*c)

    def test_symmetry(self):
        z=norm(torch.randn(32,75))[0]
        for mode in B.MODES:
            torch.manual_seed(92738)
            m=C.build("LatentSign",mode,self.data,32,8,2)
            torch.manual_seed(92738)
            u=C.build("NoForce",mode,self.data,32,8,2)
            y,od,ev,q=m.decode(z)
            v,op,ep,t=m.decode(-z)
            for a,b in ((y,-v),(od,-op),(ev,ep),(q,-t),(od+ev,u.carrier(z)[0])):
                torch.testing.assert_close(a,b,atol=1.e-5,rtol=.0001)
            self.assertLessEqual(q.abs().max().item(),1.00001)
            m.action="carrier"
            torch.testing.assert_close(m.read(z),u.carrier(z)[0],atol=1.e-5,rtol=.0001)

    def test_variants(self):
        z=norm(torch.randn(64,75))[0]
        y=torch.randn(64,517)
        for k in A.RULES:
            m=C.build(k,"Thermal1Now",self.data,32,8,2)
            cost=A.objective(m,z,y,40)
            cost.backward()
            self.assertTrue(torch.isfinite(cost))
            for name,p in m.named_parameters():
                self.assertIsNotNone(p.grad,(k,name))
                self.assertTrue(torch.isfinite(p.grad).all(),(k,name))
            torch.testing.assert_close(m(z[:2]),m(z)[:2],atol=.00001,rtol=.0001)
