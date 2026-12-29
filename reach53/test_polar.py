import unittest
import torch
from .test_disjoint import measurements
from .polar import labels,direction,ARMS,build,objective,centered,magnitude
from .frontier import slopes


class PolarTests(unittest.TestCase):
    def test_directional_derivative(self):
        torch.manual_seed(188701)
        y=torch.randn(123,16,dtype=torch.float64)
        y[:39]=y[:39,:1].clone()
        u,m=labels(y)
        self.assertEqual(int(m.sum()),39)
        g=u.mean(0,True)
        p=m.mean()
        h=direction(g)
        d=slopes(y,h.expand_as(y),torch.zeros(1,dtype=y.dtype))
        torch.testing.assert_close(d.mean(),p-magnitude(g).mean(),atol=1.e-10,rtol=1.e-10)
        x=torch.randn_like(y)
        w=direction(centered(x))
        self.assertTrue(((w*g).mean(1)<=magnitude(g)).all())

    def test_signed(self):
        p,y=measurements()
        for name in ARMS:
            a=build(name)
            e=objective(a,torch.cat((p,y),1))
            self.assertTrue(torch.isfinite(e))
            e.backward()
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in a.parameters()),name)
            with torch.no_grad():
                q=p.clone()
                q[:,:75]*=-1.6
                torch.testing.assert_close(a(q),-1.6*a(p),atol=.00004,rtol=.003)
                q[:,:75]=0.
                self.assertTrue((a(q)==0.).all())
                if name not in ("Polar","Joint","PolarWide"):continue
                dc,z,unit,field,atom,base,margin=a.path(p)
                self.assertTrue((z[margin[:,0]<=0]==0.).all())
                ok=magnitude(z)>1.e-6
                align=(field*direction(z)).mean(-1,True)
                self.assertTrue((align[ok]>=atom.sigmoid()[ok]-1.e-5).all())
