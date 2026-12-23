import torch,unittest
from . import flux,geometry,clocked
from ..h15 import reader
from ..h15.source import norm


class Current(unittest.TestCase):
    def test_travel(self):
        for key,p in geometry.PLACES.items():
            table=flux.sampling(p,reader.group(key))
            t=torch.tensor(p).float()
            # Forward and reversed planar pulses f(depth - speed*time).
            z=torch.stack([(t[:,1]+v*t[:,2]) for v in (-.8,.8)])
            c=flux.estimates(z,table.flatten(0,2).T,len(table))
            if key=="Twelve":self.assertTrue(c[:,:,0].eq(0.).all())
            else:
                torch.testing.assert_close(c[:,0,0],torch.tensor([1.,-1.]),atol=1.e-5,rtol=1.e-5)
                torch.testing.assert_close(c[:,0,0],-c[:,2,0])
            v=flux.estimates(z+2.,table.flatten(0,2).T,len(table))
            torch.testing.assert_close(c,v,rtol=1.e-5,atol=1.e-5)

    def test_no_current(self):
        d=dict(fit=[(torch.randn(300,75),torch.randn(300,16))])
        for k in geometry.PLANS:
            m=clocked.Clocked(k,"Joint",d)
            z=norm(d["fit"][0][0][:15])[0]
            p,b,h=m.decode(*m.encode(z),len(z))
            torch.testing.assert_close(p,h[:,m.central])
            m.action="invert"
            if k=="Twelve":torch.testing.assert_close(p,m(z),atol=1.e-7,rtol=1.e-6)
            else:self.assertGreater((p-m(z)).abs().mean(),1.e-8)
            m.action="reverse"
            self.assertGreater((p-m(z)).abs().mean(),1.e-8)
            p.square().mean().backward()
            self.assertTrue(torch.isfinite(m.conditions[-1].weight.grad).all())
