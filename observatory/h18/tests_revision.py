import unittest
import torch
from . import revision as R,sequence,losses
from ..h15 import reader
from ..h15.source import norm,rms

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81122)
        torch.set_num_threads(1)
        self.items=sequence.pair({k:torch.randn(11,20,20)for k in sequence.REQUIRED})
    def test_shared_inputs(self):
        for plan,count in (("FourHybrid",16),("Thermal1Now",55)):
            i,j=R.intersections(reader.geometry(plan))
            self.assertEqual(len(i),count)
            a,b=self.items[plan][::2],self.items[plan][1::2]
            self.assertTrue(torch.equal(a[:,i],b[:,j]))
            q=R.Shared(reader.geometry(plan))
            out=q(a,b)
            c,d=torch.randn_like(a),torch.randn_like(b)
            c[:,i]=a[:,i]+1
            d[:,j]=b[:,j]-2
            torch.testing.assert_close(out,q(c,d))
    def test_regret(self):
        t=torch.randn(23,300)
        pair=torch.randn(23,2,300)
        h=torch.randn(23,1,300)
        a,b=R.attributable(h,pair,t[:,None])
        torch.testing.assert_close(a-b,rms(h-t[:,None])-rms(pair-t[:,None]))
        torch.testing.assert_close(R.excess(pair,t),(a-b)[:,1]-(a-b)[:,0])
        y=torch.stack([t,t],1)
        p=torch.stack([t,-t],1)
        self.assertLess(float(R.legal_revision(p,y)),1.e-5)
        self.assertGreater(float(R.legal_revision(p,y*0)),.5)
    def test_each(self):
        for plan in ("FourHybrid","Thermal1Now"):
            t=self.items
            d={"fit":[(t[plan],t["y"])],"aux":{0:t["hidden"].flatten(1)}}
            (a,v),=losses.dense_rows(d,1)
            z,s=norm(a)
            h=v/s
            p=R.Relay(plan,d,"Kinetic")
            x,g,y=R.scaled(z,h[:,16:516].reshape(-1,5,100),
                             h[:,16:516].reshape(-1,5,100),h[:,-1])
            torch.testing.assert_close(y[:,0],y[:,1])
            for variant in ("Ground","Regret","Consistency"):
                v=losses.learn(p,z,h,len(a),len(a),variant)
                self.assertTrue(torch.isfinite(v))
                p.zero_grad(set_to_none=True)
                v.backward()
                self.assertEqual(variant=="Ground",p.common.model[0].weight.grad is not None)
                self.assertTrue(all(torch.isfinite(t.grad).all()for t in p.parameters()if t.grad is not None))
