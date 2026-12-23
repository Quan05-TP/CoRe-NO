import unittest
import torch
from . import bridge,changes,geometry


class CrossFace(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7315)
        self.z=torch.randn(160,75)
        self.data=dict(fit=[(self.z,torch.randn(160,16))])

    def test_no_within_face_prediction(self):
        for k,p in geometry.PLACES.items():
            c=bridge.moments(p,self.data["fit"])
            w,r=bridge.cross(p,c)
            side=bridge.faces(p)
            self.assertTrue((r>0).all())
            torch.testing.assert_close(w.sum(-2),torch.zeros_like(r),atol=1.e-8,rtol=0.)
            a=torch.eye(75)-w
            for j in range(4):
                self.assertEqual((a[:,:,side==j][:,:,:,side==j]!=0).sum().item(),0)
                self.assertEqual((a[:,1,side==(j^1)][:,:,side==j]!=0).sum().item(),0)
                self.assertEqual((a[:,2,side!=(j^1)][:,:,side==j]!=0).sum().item(),0)
            b=bridge.Bridge(k,"Joint",self.data)
            y,u,f=b.decode(*b.encode(self.z[:12]),8)
            torch.testing.assert_close(y[-8:],f[:,b.central])
            torch.testing.assert_close(y,b(self.z[:12]))
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(b.correct[-1].weight.grad).all())

    def test_revision(self):
        a,b,c=torch.randn(3,40,4,20)
        torch.testing.assert_close(changes.values(a,b,c),bridge.rms(a-c)-bridge.rms(b-c))
        d=changes.coefficients()
        torch.testing.assert_close(d@d.T,torch.eye(100))
        for name in geometry.PLANS:
            teacher=changes.Intersection(name)
            x=self.z[:8]
            q=x.clone()
            for j,ii in enumerate((teacher.i,teacher.j)):
                other=torch.ones(75,dtype=torch.bool)
                other[ii]=False
                q[j::2,other]+=100.
            torch.testing.assert_close(teacher(x),teacher(q))
