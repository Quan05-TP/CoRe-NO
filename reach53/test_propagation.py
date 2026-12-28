import unittest
import numpy as np
import torch
from .geometry import LONG, ACTIVE, CROSS
from .propagation import compile_laws
from .frames import objective_pair
from .source import pack, draw
from .pilot import build


class Laws(unittest.TestCase):
    def test_true_omission(self):
        for l,a in [(CROSS,0), (LONG[1],0), (ACTIVE[-1],22)]:
            r,u,s,idx,p,v,k=compile_laws(l.view(a),return_checks=True)
            eye = np.eye(75)
            w = eye[idx[:,-1]]-eye[idx[:,-2]]-u.transpose(0,2,1)
            np.testing.assert_allclose(w[:,np.arange(len(idx))[:,None],idx],0.,atol=1.e-10)
            np.testing.assert_allclose(p.sum(2),0.,atol=1.e-8)
            np.testing.assert_allclose(r.sum(1),0.,atol=1.e-8)
            self.assertGreater(v.min(),0.)
            self.assertGreater(s.min(),0.)
            self.assertGreater(np.linalg.eigvalsh(k).min(),-1.e-7)

    def test_weighting_of_unobservable(self):
        labels = torch.zeros(4,3,16)
        labels[1] += 1.
        out=torch.randn_like(labels,requires_grad=True)
        gain=torch.tensor([1.e-17,.5e-15,1.,1.]).view(4,1,1)
        y,p = objective_pair(labels,out,gain)
        self.assertLessEqual(float(y.abs().max()),12.00001)
        torch.testing.assert_close(p[2:],out[2:])
        (y-p).square().mean().backward()
        self.assertTrue(torch.isfinite(out.grad).all())

    def test_value_isolation(self):
        torch.set_num_threads(1)
        layout=ACTIVE[0]
        a=pack(layout,*draw(layout,2,4,50222))[:,:77]
        mask=torch.ones_like(a[:,:75],dtype=torch.bool)
        mask[:,::5]=False
        b=a.clone()
        b[:,:75][~mask]=1.e8
        for name in ("SHRED","Position","Senseiver","MaskedFNO","FLRONet",
                     "Reach","SingleHead","Bridge","Path"):
            m=build(name).eval()
            with torch.no_grad():
                torch.testing.assert_close(m(a,mask),m(b,mask),atol=0.,rtol=0.)
                z=m(a)
                torch.testing.assert_close(m(a[:1]),z[:1],atol=5.e-5,rtol=.001)
                if name in ("Reach","Bridge","Path"):
                    neg=a.clone()
                    neg[:,:75]*=-1
                    torch.testing.assert_close(m(neg),-z,atol=2.e-6,rtol=.0002)


if __name__=="__main__":
    unittest.main()
