"""The three named source mechanisms share the same legal input information."""
import unittest
import torch
from . import geometry,local
from ..h15.source import norm
from ..h15 import predict


class Checkpoint(unittest.TestCase):
    def test_archive(self):
        torch.manual_seed(98657)
        x=torch.randn(192,75)
        data=dict(fit=[(x,torch.randn(192,16))])
        dummy=dict(fit=[(torch.eye(75),torch.zeros(75,16))])
        for name in geometry.PLANS:
            for arm in ("Match.Joint","Arrival.Joint","Flow.Joint"):
                m=local.model(name,arm,data)
                model=local.model(name,arm,dummy)
                blob=dict(weights=m.state_dict(),buffers=dict(m.named_buffers()))
                predict.restore(model,blob,"cpu")
                z,_=norm(x[:16])
                p,b,w=m.components(z)
                torch.testing.assert_close(p,(b*w).sum(1))
                torch.testing.assert_close(model(z),p)
                torch.testing.assert_close(model(z[:5]),p[:5],rtol=5.e-5,atol=1.e-5)
