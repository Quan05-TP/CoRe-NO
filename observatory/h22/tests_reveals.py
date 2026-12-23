import torch
import numpy as np
import unittest
from . import reveals as R,bank as B
from ..h15.source import norm

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(121213)

    def test_sequence(self):
        x=torch.randn(101,75)
        for k in ("Revelation","RandomReveal","BackwardReveal","SameStation"):
            for mode in B.MODES:
                mask=R.timeline(B.geometry(mode)[0],k)
                self.assertTrue((mask[1:]>=mask[:-1]).all())
                mat,action,delta=R.prefix_filters([(x,x)],mask)
                for t in range(5):
                    self.assertFalse(mat[t][~mask[t]].abs().max().item()>1.e-7 if t<4 else False)
                    torch.testing.assert_close(action[t]@mat[t],mat[t],atol=1.e-5,rtol=1.e-6)
                    torch.testing.assert_close(delta[:t+1].sum(0),action[t],atol=2.e-6,rtol=1.e-6)
                    torch.testing.assert_close(action[t].sum(0),torch.zeros(75),rtol=0.,atol=3.e-6)
                torch.testing.assert_close(action[-1],mat[-1],rtol=1.e-6,atol=2.e-7)
                z=norm(x)[0].double()
                g=z.T@z/len(x)+torch.eye(75)*.006
                for i in range(5):
                    for j in range(i):
                        m=delta[j].double().T@g@delta[i].double()
                        self.assertLess(float(m.abs().max()),1.e-6)

    def test_invariance(self):
        for mode in B.MODES:
            x=torch.randn(62,75)
            y=torch.randn(62,16)
            for kind in ("Revelation","RandomReveal","BackwardReveal"):
                m=R.Reveal(mode,[(x,y)],kind,h=32,k=8,depth=2)
                for t,j in [(0,1),(1,3),(2,4)]:
                    mask=m.present[j]
                    x0=x*mask+(1.-mask)*torch.randn_like(x)*10.
                    q=m.history(x)[0][:,t]
                    f=m.history(x0)[0][:,t]
                    torch.testing.assert_close(q,f)
                    index=torch.full((len(x),),j,dtype=torch.long)
                    p=m.propagate(q,index)
                    v=m.propagate(f,index)
                    for a,b in zip(p,v):torch.testing.assert_close(a,b)
                    if t==2:torch.testing.assert_close(p[0],m.field(norm(x)[0]),atol=1.e-5,rtol=1.e-4)

    def test_rank(self):
        h=R.frame_basis()
        torch.testing.assert_close(h@h.T,torch.eye(5))
        x=torch.randn(4,5,100)
        q=R.signature(x,h)
        torch.testing.assert_close(q[:,:,1:].mean(2),torch.zeros(4,5),rtol=0.,atol=1.e-6)
        out=h.T@(q[:,:,:1]/5.+q[:,:,1:])
        torch.testing.assert_close(out,x)

    def test_learning(self):
        z=norm(torch.randn(64,75))[0]
        r=R.Reveal("Twelve",[(z,z)],h=32,k=8,depth=2)
        loss=R.objective(r,z,torch.randn(64,517),40)
        loss.backward()
        for k,p in r.named_parameters():
            self.assertIsNotNone(p.grad,k)
            self.assertTrue(torch.isfinite(p.grad).all(),k)


    def test_physical(self):
        x=torch.randn(62,75)
        y=torch.randn(62,16)
        for mode in B.MODES:
            m=R.Reveal(mode,[(x,y)],h=32,k=8,depth=2)
            est=m.early(x)
            for i,j in enumerate([1,3]):
                v=x+(1.-m.present[j])*torch.randn_like(x)*3000.
                for a,b in zip(m.early(v),est):
                    torch.testing.assert_close(a[:,i],b[:,i],rtol=0,atol=0)
            f=torch.randn_like(est[0])
            g=torch.randn_like(est[0])
            act=R.depth_value(est[0],f,g,m.shell)
            self.assertEqual(act.shape,(62,2,10))
            self.assertLessEqual(float(act.abs().max()),1.00001)
            inv=R.depth_value(f,est[0],g,m.shell)
            torch.testing.assert_close(act[:,:,:5],-inv[:,:,:5])
            torch.testing.assert_close(act[:,:,5:],inv[:,:,5:])
            ident=R.depth_value(est[0],est[0],g,m.shell)
            self.assertLess(float(ident.abs().max()),1.e-6)
