import unittest
from . import supply as S
import torch
import numpy as np

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6811)
    def test_sampler(self):
        counts=[32]*16
        g=torch.Generator(device="cpu").manual_seed(8337)
        ids=S.draw(counts,320*16,g,6).view(16,16,-1).transpose(0,1)
        for a in ids:
            for j,u in enumerate(a):
                self.assertEqual(len(u),20)
                self.assertTrue(torch.all((u>=32*j)&(u<32*(j+1))))
                if j>=6:
                    k=4 if j<10 else 2
                    self.assertTrue(torch.equal(u%k,torch.arange(k).repeat(20//k)))
                    self.assertTrue(torch.all((u//k).view(-1,k).diff()==0))
    def test_folds(self):
        a,b,c=np.random.default_rng(478).uniform(-1.,1.,(3,32,140))
        S.audit_pilots(a,dict(fit=[b],dev=[c]))
        for entry in (a,b):
            with self.assertRaises(ValueError):
                S.audit_pilots(a,dict(fit=[b],dev=[entry]))
    def test_tag(self):
        x=torch.randn(16,32,75)
        y=torch.randn(16,32,500)
        x[10:,1::2,8:16]=x[10:,::2,:8]
        u=dict(fit=[(a,b[:,S.B.CENTER])for a,b in zip(x,y)],
                aux={i:y[i]for i in range(6,16)})
        many=S.rows(u)
        for i,(a,b) in enumerate(many):
            self.assertTrue(torch.equal(y[i][:,S.B.CENTER],b[:,:16]))
            if i<6:
                self.assertTrue((b[:,16:]==0).all())
                continue
            self.assertTrue(torch.equal(y[i],b[:,16:516]))
            s=S.norm(a)[1]
            q=b[:,-1:]/s
            if i<10:torch.testing.assert_close(q.view(-1,4).mean(1),torch.ones(8))
            else:torch.testing.assert_close(q.view(-1,2).amax(1),torch.ones(16))
