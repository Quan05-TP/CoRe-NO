import unittest
import torch
from .compass import ARMS, build, secants
from .geometry import PRIMARY, UNSEEN
from .frames import Public, frames
from .source import INDEX
from .budget import common_loss
from .test_witness import sample


class Tests(unittest.TestCase):
    def test_affine(self):
        p=Public()
        # Test every chart independently and both types of transverse skew.
        ids=[INDEX[l,0] for l in PRIMARY+UNSEEN]
        xy=p.coords[ids]
        u,v=xy.unbind(-1)
        d=torch.arange(9,dtype=u.dtype).view(1,1,9,1)-5.
        vals=d*u[:,:,None,:]+.75*v[:,:,None,:]+2.
        meta=torch.cat((xy.flatten(2)/16.,torch.ones_like(u)),2)
        out=secants(vals.flatten(2),meta)
        self.assertEqual(out.shape,(18,8,9,12))
        torch.testing.assert_close(out,-d.expand_as(out))
        m=build("Compass")
        torch.testing.assert_close(m.public.core[:,0]@m.axis,-m.to_slope)
        self.assertGreater(float(m.to_slope),4.)

    def test_signed(self):
        a=sample()
        x=a[:,:77]
        ok=torch.rand(len(x),75)>.18
        b=x.clone()
        b[:,:75]=torch.where(ok,5.-2.*b[:,:75],871.)
        for arm in ARMS:
            model=build(arm)
            with torch.no_grad():
                out=model(x,ok)
                torch.testing.assert_close(model(b,ok),-2.*out,atol=1.e-5,rtol=2.e-5)
                torch.testing.assert_close(out[0],model(x[:1],ok[:1])[0],atol=2.e-6,rtol=2.e-5)
            obj=common_loss(model,a)
            obj.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_square(self):
        # The 25th site breaks square symmetry. Transform that coordinate
        # as well as the readings. A missing value leaves its design known.
        x=sample()[:12,:77]
        net=build("Compass")
        p=net.public
        with torch.no_grad():
            ref=net(x)
            r=torch.tensor(frames(),dtype=torch.float32)
            original=p.coords[:,0,24].clone()
            p.coords=p.coords.clone()
            for g in range(8):
                rot=x.clone()
                rot[:,:75]=x[:,:75].view(-1,3,25)[:,:,net.public.perm[g]].flatten(1)
                p.coords[:,:,24]=((original@r[g].T)[:,None,None,:]@r.transpose(-1,-2)).squeeze(-2)
                z=net(rot)
                torch.testing.assert_close(z[:,:,net.public.back[g]],ref,rtol=2.e-5,atol=2.e-6)
