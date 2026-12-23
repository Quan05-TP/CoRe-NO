import unittest
import torch
from . import ray,geometry
from ..h15.source import norm


class RayTest(unittest.TestCase):
    def test_coordinates(self):
        # Unit change at every time. Difference per time must equal one
        # even when both histories skip observations at several lags.
        for name,p in geometry.PLACES.items():
            g=8 if name=="Twelve"else 4
            a,b=ray.points(p,g)
            target=torch.tensor(p[:,2].copy()).float()
            torch.testing.assert_close(target@b,torch.ones(b.size(1)))
            self.assertTrue((a[...,0]+.5*a[...,3]<=0.).all())
            self.assertTrue((a[...,3]>0.).all())
            self.assertTrue(((a[...,2]<=0.)|(a[...,2]>=11.)|
                             (a[...,1]<0.)|(a[...,1]>10.)).all())

    def test_correction(self):
        torch.manual_seed(1493)
        d=dict(fit=[(torch.randn(180,75),torch.randn(180,16))])
        for name,p in geometry.PLACES.items():
            m=ray.Ray(name,"Joint",d)
            z,s=norm(torch.randn(17,75))
            a,b,f=m.decode(*m.encode(z),15)
            h,pre,post=m.decode(*m.encode(z),len(z),True)
            torch.testing.assert_close(h[-15:],f)
            self.assertTrue((post.norm(dim=1)<=pre.norm(dim=1)+1.e-6).all())
            self.assertGreater((pre.norm()-post.norm()).item(),1.e-6)
            torch.testing.assert_close(m(z),h[:,m.central])
            m.action="off"
            y,x,t=m.decode(*m.encode(z),len(z),True)
            torch.testing.assert_close(x,t)
            m.action="reverse"
            q=m(z)
            self.assertGreater((q-a).abs().max(),1.e-6)
            m.action=None
            y,l=m.learning(z,None,15)
            (y.square().mean()+l).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()))
