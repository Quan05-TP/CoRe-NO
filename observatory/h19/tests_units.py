import unittest
import torch
from . import geometry,units
from ..h18 import losses
from ..h15.source import norm
from ..h17 import ascent


class SourceWeights(unittest.TestCase):
    def test_neutral(self):
        d=dict(fit=[],aux={})
        for j in range(4):
            x=torch.randn(50,75)
            x[1::2,8:16]=x[::2,:8]
            y=torch.randn(50,16)
            if j>=2:d["aux"][j]=torch.randn(50,500)
            d["fit"].append((x,y))
        m=ascent.build("Thermal1Now","Joint",d)
        a=losses.dense_rows(d,2)
        for scheme in ("Scale","Tangent","Strong"):
            factors=units.precondition(m,d["fit"],scheme)
            self.assertAlmostEqual(float(factors.mean()),1.,places=5)
        rows=units.attach(a,torch.ones(4))
        z,s=norm(torch.cat([p[0]for p in rows]))
        y=torch.cat([p[1]for p in rows])/s
        actual=units.objective(m,z,y,100,100)
        reference=losses.learn(m,z,y[:,:-1],100,100,"Consistency")
        torch.testing.assert_close(actual,reference)
        actual.backward()
        self.assertTrue(torch.isfinite(m.enc.weight.grad).all())
