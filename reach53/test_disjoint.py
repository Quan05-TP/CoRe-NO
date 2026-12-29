import unittest
import numpy as np
import torch
from .aperture import GAPS,design,CORE
from .aperture_source import WIDTH,choose
from .aperture_reader import Chord
from .disjoint import ARMS,pack,loss,Support
from .disjoint_fit import loss as reader_loss
from .disjoint_source import seed_for,BLOCKS
from .shells import instruments,Shell,MOMENTS
from .medium_source import seedof


def measurements():
    torch.manual_seed(961)
    x=torch.randn(36,WIDTH)
    x[:,27]=torch.arange(36)%18//6
    x[:,28]=.32
    a=torch.arange(len(x))%6
    return choose(x,a),x[:,-16:]


class Tests(unittest.TestCase):
    def test_maps(self):
        q=instruments().double().numpy()
        for index in range(18):
            g=GAPS[index//6]
            x=design(g)[index%6]
            u=x[:,2]*(.7+.03*x[:,0]-.081*x[:,1])+2.3+.2*x[:,0]
            a=u@q[index]
            target=np.asarray([.7+.03*i-.081*j for i,j in CORE])
            np.testing.assert_allclose(a[:16],target,atol=2.e-5)
            np.testing.assert_allclose(a[16:32],target,atol=2.e-5)
            np.testing.assert_allclose(a[32:48],0.,atol=2.e-5)
            np.testing.assert_allclose(a[-75:],0.,atol=2.e-5)

    def test_separate_seeds(self):
        q={seed_for(a,s,i)for a in range(4)for s in range(8)for i in range(BLOCKS)}
        r={seedof(a,s)for a in range(4)for s in range(8)}
        self.assertEqual(len(q),4*8*BLOCKS)
        self.assertEqual(len(r),32)
        self.assertGreater(min(r)-max(q),1000000)

    def test_calibration(self):
        p,y=measurements()
        for kind in ["FullSlope","SelfScale"]:
            m=Chord(kind)
            packed=pack(p,m,y)
            f,b,dc,u=pack(p,m)
            self.assertTrue(torch.equal(torch.cat([f,b],1),packed[:,:-16]))
            self.assertTrue((u>0).all())
            torch.testing.assert_close((b+dc)*u,m(p))
            for name in ARMS:
                net=Support(name)
                v=loss(net,packed)
                v.backward()
                self.assertTrue(torch.isfinite(v))
                self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters()))
                self.assertTrue(torch.isfinite(net(f,b)).all())
                self.assertFalse(any(q.grad is not None for q in m.parameters()))

    def test_signed(self):
        p,y=measurements()
        q=p.clone()
        q[:,:75]=-q[:,:75]
        for name in MOMENTS:
            m=Shell(name)
            torch.testing.assert_close(m(p),-m(q),atol=1.e-5,rtol=1.e-4)
            v=reader_loss(m,torch.cat([p,y],1))
            v.backward()
            self.assertTrue(torch.isfinite(v))
            self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all()for q in m.parameters()))
