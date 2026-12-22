import unittest
import numpy as np
import torch
from . import menu,policy,laws,prepare,calibration,model


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(83)

    def test_unique(self):
        self.assertEqual(len(np.unique(menu.PLANS,axis=0)),48)
        for plan in menu.PLANS:
            self.assertEqual(len(np.unique(plan,axis=0)),75)
            np.testing.assert_array_equal(plan[:50],menu.FIRST)
            self.assertFalse(np.all((plan[:,2:]>=5)&(plan[:,2:]<15),axis=1).any())

    def test_information(self):
        x=self.rng.normal(size=(13,9,3,20,20))
        p=policy.Policy(menu.select(x,menu.FIRST),self.rng.normal(size=(13,48)))
        for method in menu.POLICIES:
            choose=lambda a:p.decide(a,method)
            read,idx=menu.acquire(x,choose)
            poison=np.full_like(x,np.nan)
            for j,k in enumerate(idx):
                poison[j][tuple(menu.PLANS[k].T)]=read[j]
            actual,decisions=menu.acquire(poison,choose)
            np.testing.assert_array_equal(read,actual)
            np.testing.assert_array_equal(idx,decisions)
            if method!="Random":
                for j in range(len(x)):
                    self.assertEqual(idx[j],choose(read[j:j+1,:50])[0])

    def test_projection(self):
        r=laws.ROT
        np.testing.assert_allclose(r.T@r,np.eye(16),atol=1.e-12)
        y=self.rng.normal(size=(32,16))
        z=self.rng.normal(size=(64,16,14))
        s=np.ones((64,1))
        pred,info=calibration.calibrate(np.vstack((y,y)),z,s,y)
        np.testing.assert_allclose(pred,y,atol=1.e-9)
        neg,_=calibration.calibrate(np.vstack((-y,y)),z,s,y)
        self.assertLess(np.linalg.norm(neg),.02*np.linalg.norm(y))
        self.assertTrue(np.all(info["prob"]>.99))
        inputs=self.rng.normal(size=(64,16))
        single=calibration.calibrate(inputs[:33],z[:33],s[:33],y)[0]
        batch=calibration.calibrate(inputs,z,s,y)[0]
        np.testing.assert_allclose(single,batch[:1])

    def test_law(self):
        gains=laws.reductions()
        self.assertTrue((gains>=-1.e-8).all())
        self.assertTrue((gains<=1.).all())
        for i in range(1,48,4):
            self.assertLess(np.abs(gains[1::4,i]).max(),1.e-8)

    def test_units(self):
        x=self.rng.normal(size=(48,9,3,20,20))
        z=menu.select(x,menu.PLANS)
        n,s=menu.normalize(z,np.arange(len(z)))
        b=x*np.array([4,2,6])[None,None,:,None,None]+3
        u,v=menu.normalize(menu.select(b,menu.PLANS),np.arange(len(z)))
        np.testing.assert_allclose(n,u,atol=1.e-8)
        np.testing.assert_allclose(s*4,v)

    def test_neural(self):
        torch.manual_seed(31)
        z=torch.randn(8,75)
        ids=torch.arange(8)
        f=torch.randn(8,16,14)
        y=torch.randn(8,16)
        for name in model.ARMS:
            m=model.Reader(name)
            value=m.loss(z,ids,f,y)
            value.backward()
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(m(z,ids,f)[:1],m(z[:1],ids[:1],f[:1]),atol=5.e-6,rtol=1.e-4)


if __name__=="__main__":
    unittest.main()
