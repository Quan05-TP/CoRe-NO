import unittest
import torch
from . import path_audit as audit
from .test_disjoint import measurements
from .path_operator import Field


class GeometryTest(unittest.TestCase):
    def test_hull(self):
        # Triangle x+y<=1 on the xy plane with two repeated vertices.
        u = torch.eye(3, dtype=torch.double)
        vertices = torch.stack([u[0]*0., u[0], u[1], u[0], u[1]])
        y = torch.tensor([[.2,.1,0.], [1.,1.,0.], [-1.,-1.,1.],
                          [.5,.5,1.], [0.,2.,1.]], dtype=u.dtype)
        span, hull, rank = audit.projections(y, vertices[None].expand(len(y), -1, -1))
        torch.testing.assert_close(span, y[:, 2]/(3.**.5))
        torch.testing.assert_close(3*hull.square(), y.new_tensor([0., .5, 3., 1., 2.]))
        torch.testing.assert_close(rank, rank*0.+2.)
        for scale in (1.e-8, 2300.):
            s, h, _ = audit.projections(y*scale, vertices[None].expand(len(y), -1, -1)*scale)
            torch.testing.assert_close(s/scale, span)
            torch.testing.assert_close(h/scale, hull)

    def test_zero(self):
        v = torch.zeros(4, 5, 16, dtype=torch.double)
        y = torch.randn(4, 16, dtype=torch.double)
        s, h, r = audit.projections(y, v)
        torch.testing.assert_close(s, audit.norm(y))
        torch.testing.assert_close(h, s)
        torch.testing.assert_close(r, r*0.)

    @torch.no_grad()
    def test_replay(self):
        net = Field("FieldStep").eval()
        p, y = measurements()
        for t in (p, torch.cat((0.*p[:, :75], p[:, 75:]), 1)):
            decoded = audit.extract(net, t)
            self.assertEqual(decoded.shape, (len(y), audit.WIDTH))
            v = audit.describe(y.double(), decoded.double(), net(t).double())
            self.assertTrue(torch.isfinite(v).all())
