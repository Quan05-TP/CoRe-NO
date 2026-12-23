"""Budget, information, invariance and replay checks."""
import unittest
from . import matrix as B,nominate,pilot,stock,predict,seal
from ..h15 import fit,formal
import torch,numpy as np

class Controls(unittest.TestCase):
    def test_plan(self):
        for stage,k in zip(B.STAGES,(768,576,288)):
            self.assertEqual(len(B.jobs(stage)),k)
            slots=[d[0]for d in B.jobs(stage).values()]
            self.assertEqual([slots.count(i)for i in range(8)],[k//8]*8)
        self.assertEqual(len(nominate.selection()),112)
        for m,lib in B.ARMS.items():
            sources=stock.sources(m)
            self.assertEqual(B.BATCH%len(sources),0)
            self.assertTrue(set(B.NOMINEES)<=set(lib))
            self.assertEqual(len(lib),len(set(lib)))
            if m in ("wave","flow"):
                self.assertTrue(not set(sources).intersection(stock.sources("flow"if m=="wave"else"wave")))
            for arm in lib:
                n=B.count(m,arm)
                self.assertEqual(n,(B.BATCH//len(sources))*sum(s in stock.META for s in sources)if B.dense(arm)else 0)
    def test_dense(self):
        a=torch.randn(9,75)
        data={"fit":[(a,torch.randn(9,16))]}
        for name in B.PLANS:
            for arm in B.MATCHED:
                m=B.network(name,arm,data)
                y=torch.randn(9,516)
                y[:-3,16:]=float("nan")
                v=m.loss(a,y,3)
                v.backward()
                self.assertTrue(torch.isfinite(v))
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()for p in m.parameters()))
                ck=dict(weights=formal.tocpu(m.state_dict()),buffers=formal.tocpu(dict(m.named_buffers())))
                t=predict.rebuild(name,arm,ck,"cpu")
                torch.testing.assert_close(m(a),t.field(a)[:,m.central])
    def test_pilot(self):
        x=torch.randn(54,16)
        d=pilot.Pilot()
        self.assertRaises(ValueError,d,torch.randn(54,75))
        for idx in pilot.index():
            a,b=x.chunk(2,1)
            torch.testing.assert_close(d(x),d(torch.cat([a[:,idx],b[:,idx]],1)))
        torch.testing.assert_close(d(3*x-1.42),d(x))
        y=torch.randn(54,16)
        v=pilot.targets(x,y,torch.stack((y,y*0.),1))
        self.assertTrue((v[:,0]>v[:,1]).all())
    def test_policy_names(self):
        for key,pair in seal.inventory().items():
            self.assertIn(key[0],(*B.STAGES,"policy","classical"))
        self.assertEqual(len(seal.inventory()),sum(len(B.jobs(s))for s in B.STAGES)+40+110)
if __name__=="__main__":unittest.main()
