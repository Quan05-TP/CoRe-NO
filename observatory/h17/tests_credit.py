import unittest,torch
from . import credit
from ..h15 import laws
class Gains(unittest.TestCase):
    def test_telescope(self):
        torch.manual_seed(415)
        z=torch.randn(75,16)
        q=torch.randn(75,16)
        z[:5]=0
        q[:2]=0
        d,s,u=credit.truth(z,q)
        torch.testing.assert_close(u[:,0],torch.zeros(len(z)))
        torch.testing.assert_close(u[:,15],s.sum(1),atol=2.e-6,rtol=1.e-5)
        t=torch.linalg.vector_norm(q,dim=1)-torch.linalg.vector_norm(q-z,dim=1)
        torch.testing.assert_close(t,4*credit.unit(z)[:,0]*s.sum(1),atol=2.e-6,rtol=2.e-5)
        self.assertTrue((u.abs()<=1.25001).all())
        self.assertEqual(len(credit.designs().unique(dim=0)),21)
        torch.testing.assert_close(credit.designs()[15],torch.ones(16))
        U=laws.dct()
        _,_,p=credit.truth(z@U,q@U)
        for i in range(21):
            w=(z@U*credit.designs()[i])@U.T
            t=torch.linalg.vector_norm(q,dim=1)-torch.linalg.vector_norm(q-w,dim=1)
            torch.testing.assert_close(t,4*credit.unit(z@U)[:,0]*p[:,i],atol=2.e-6,rtol=2.e-5)
    def test_valid(self):
        a=torch.randn(43,16)
        f=torch.randn(43,16,34)
        y=torch.randn(43,16)
        cal=credit.train(a,f,y,420,steps=4,batch=12)
        out=credit.assess(cal,a,f,torch.ones(43,1))
        self.assertEqual(out["utility"].shape,(43,21))
        self.assertTrue(torch.all(out["utility"][:,0]==0))
        self.assertTrue((out["soft"].abs()<=2.).all())
        self.assertTrue(torch.isfinite(out["prob"]).all())
if __name__=="__main__":unittest.main()
