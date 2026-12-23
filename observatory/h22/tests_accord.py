import unittest
import torch
from . import accord as A,bank as B,compare as C
from ..h15.source import norm

class Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(372139)
        a=torch.randn(16,128,75)
        u=torch.randn(16,128,500)
        self.data=dict(fit=list(zip(a,u[:,:,B.CENTER])),aux={i:u[i]for i in range(6,16)})

    def test_basis(self):
        a,b=A.projections("cpu")
        torch.testing.assert_close(a@a,a)
        torch.testing.assert_close(b@b,b)
        torch.testing.assert_close(a@b,a*0.)
        y=torch.randn(34,500,dtype=a.dtype)
        x=A.signature(y)
        self.assertEqual(x.shape,(34,112))
        torch.testing.assert_close(x[:,:16]+x[:,16:32],y[:,B.CENTER])
        torch.testing.assert_close(A.signature(-y),-x)

    def test_coherence(self):
        u=torch.rand(10,4)
        a=u[:,None,:].expand(-1,10,-1).clone()
        p=torch.ones(10,10)*.1
        match=A.rels(a,p)
        self.assertGreater(float(match.min()),.9)
        a[:,0]*=-1.
        opposite=A.rels(a,p)
        self.assertLess(float(opposite[:,0].max()),-.9)
        p.zero_()
        p[:,1]=1.
        torch.testing.assert_close(A.rels(a,p)[:,1],torch.zeros(10))

    def test_equivalence(self):
        z=norm(torch.randn(32,75))[0]
        for mode in B.MODES:
            torch.manual_seed(712096)
            m=C.build("BlindAccord",mode,self.data,32,8,2)
            torch.manual_seed(712096)
            f=C.build("NoForce",mode,self.data,32,8,2)
            for u,v in ((m.encoder,f.encoder),(m.out,f.out),(m.decision,f.decision)):
                for i,j in zip(u.parameters(),v.parameters()):torch.testing.assert_close(i,j)
            torch.testing.assert_close(m.read(z),f.carrier(z)[0],atol=1.e-5,rtol=.0001)
            v=m(z)
            torch.testing.assert_close(v,m.read(z)[:,B.CENTER])

    def test_learning(self):
        z=norm(torch.randn(64,75))[0]
        t=torch.randn(64,517)
        for k in ("Accord","SourceOnly","RawAccord","Discord","SplitAccord","SignedAccord"):
            m=C.build(k,"Twelve",self.data,32,8,2)
            value=A.objective(m,z,t,40)
            value.backward()
            for name,p in m.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
            v,q,sign,c=m.stages(z)
            torch.testing.assert_close(q.sum(-1),torch.ones(len(v),4))
            torch.testing.assert_close(v[:2],m.read(z[:2]),atol=.00001,rtol=.0001)
            self.assertLessEqual(float(sign.detach().abs().max()),1.0001)
