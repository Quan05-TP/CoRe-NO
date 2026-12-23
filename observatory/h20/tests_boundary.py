import unittest
import numpy as np
import torch
from . import boundary as B,packets as P,stream as S,reliability as R

class TestDecision(unittest.TestCase):
    def test_utility(self):
        w,t=B.axes()
        r=torch.linspace(0,2,17)
        g,c=B.table(w,t,r)
        x,z=torch.meshgrid(w,t,indexing="ij")
        y=torch.stack([x.flatten(),z.flatten()],1).double()
        true=torch.linalg.vector_norm(y,dim=1)[:,None]-torch.linalg.vector_norm(
           y[:,None]-r[None,:,None]*torch.tensor([1.,0.]),dim=2)
        torch.testing.assert_close(g.double(),true,atol=3.e-6,rtol=1.e-6)
        torch.testing.assert_close(c[:,1:],(true[:,1:]>0).float())
        self.assertLess(float(g.diff(n=2,dim=1).max()),2.e-6)
        a=torch.zeros_like(y)
        a[:,0]=1.
        label=B.posterior_labels(a,y,w.double(),t.double())
        torch.testing.assert_close(label,torch.eye(len(y),dtype=torch.float64),
                                   atol=1.e-6,rtol=1.e-6)

    def test_validity(self):
        torch.manual_seed(13)
        q=torch.from_numpy(P.masks())
        x=torch.randn(len(q),S.N)
        y=torch.randn(len(q),S.Y)
        z=torch.where(q,x,torch.nan)
        model=B.Estimate("pace-phase")
        a,f=model.statistics(z,q)
        torch.testing.assert_close(a,model(x,q),atol=2.e-7,rtol=2.e-6)
        with torch.no_grad():
            d=model.bound.actions(f)
            self.assertTrue((d["values"].diff(n=2,dim=1)<1.e-5).all())
            self.assertTrue((d["probs"].diff(dim=1)<1.e-5).all())
        # Only the uncertainty subnetwork may use the distribution loss.
        loss=model.bound.loss(a,y,f).mean()
        loss.backward()
        self.assertTrue(all(t.grad is None for t in model.map.parameters()))
        self.assertTrue(all(t.grad is not None for t in model.bound.parameters()))
        self.assertTrue(torch.isfinite(loss))

    def test_no_cal_leak(self):
        g=np.random.default_rng(257)
        torch.manual_seed(43)
        m=B.Estimate("pace-direct")
        samples=g.normal(size=(96,S.D)).astype("f4")
        c=R.Calibration(samples,[32,32,32],m,device="cpu")
        test=g.normal(size=(64,S.N)).astype("f4")
        masks=P.masks()
        a,z=R.B.read(m,test,masks,"cpu")
        first=c.apply(test,masks,a,z)
        again=c.apply(np.where(masks,test,np.nan),masks,a,z)
        for k in first:np.testing.assert_allclose(first[k],again[k])
        self.assertTrue(np.all(first["gap"]>=0))
