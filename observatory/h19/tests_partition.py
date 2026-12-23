import torch,unittest
from . import partition,geometry
from ..h15.source import norm


class TestSpatial(unittest.TestCase):
    def test_match(self):
        data=dict(fit=[(torch.randn(256,75),torch.randn(256,16))])
        for name in geometry.PLANS:
            for rule in ("Fixed","Joint"):
                seed=35819
                torch.manual_seed(seed)
                p=partition.Partition(name,rule,data)
                torch.manual_seed(seed)
                q=partition.arrival.Arrival(name,rule,data)
                z=norm(torch.randn(13,75))[0]
                (h,a),s=p.encode(z)
                w=partition.share(a,p.profiles,p.order)
                torch.testing.assert_close(w.mean(1),torch.ones(13,500))
                self.assertGreater(float(w.std()),1.e-6)
                y=p(z)
                torch.testing.assert_close(y,p.decode((h,a),s,13)[2][:,p.central])
                p.action="uniform"
                torch.testing.assert_close(p(z),q(z))
                loss=y.square().mean()
                loss.backward()
                self.assertTrue(torch.isfinite(p.weights[0].weight.grad).all())
                self.assertGreater(float(p.weights[0].weight.grad.norm()),0.)
