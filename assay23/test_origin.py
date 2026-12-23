import unittest
import numpy as np
import torch
from observatory.h22 import bank, shells
from . import origin as O
from .test_transport import fake

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_measurement(self):
        for mode in bank.MODES:
            m=O.Reader(mode,fake(mode),"Origin",48,12,2)
            clock=torch.tensor(bank.geometry(mode)[0][:,2],dtype=torch.float32)
            q=m.clock.view(75,16,2).flatten(1)
            x=(clock@q).view(16,2)
            torch.testing.assert_close(q.sum(0),torch.zeros(32),atol=3.e-7,rtol=0.)
            torch.testing.assert_close(x[:,0],torch.ones(16))
            torch.testing.assert_close(x[:,1],torch.zeros(16),atol=3.e-7,rtol=0.)
            v=((clock.square()*.5)@q).view(16,2)
            self.assertTrue((v[:,1]>=0.).all()and(v[:,1]<=1.00001).all())
            n=int((v[:,1]>0.).sum())
            self.assertEqual(n,16 if mode=="Twelve"else 8)
            if n==8:torch.testing.assert_close(v[8:,1],torch.zeros(8))
            torch.testing.assert_close(v[:,0],torch.full((16,),-.5))
            self.assertFalse(m.rays.lt(0).any() or m.rays.ge(100).any())

    def test_invertibility(self):
        mode=bank.MODES[0]
        m=O.Reader(mode,fake(mode),"Origin",48,12,2).double()
        f=torch.randn(19,500,dtype=torch.double)
        z=torch.randn(19,75,dtype=torch.double)
        r=O.exterior(z,m)
        a,p,l,v=O.components(f,m,r)
        tx,tr,phase=shells.reduce(f.numpy())
        np.testing.assert_allclose(a[...,0].numpy()+1j*a[...,1].numpy(),phase)
        attached=O.product(r[:,:,None,:],a)
        torch.testing.assert_close(p[:,:,:5].cumsum(2),attached)
        np.testing.assert_allclose(tx.sum(1),l[:,-1,1].numpy(),atol=1.e-7)
        # A global change of sign preserves inter-depth phase and
        # reverses all externally referenced and scale coordinates.
        b,q,s,w=O.components(-f,m,r)
        torch.testing.assert_close(O.product(a[:,:,:1],a[:,:,1:]),O.product(b[:,:,:1],b[:,:,1:]))
        for x,y in ((p,q),(l,s),(v,w)):torch.testing.assert_close(x,-y)
        good=O.rule(f,f,torch.ones(19,1),z,m)
        flip=O.rule(f,-f,torch.ones(19,1),z,m)
        self.assertTrue(max(good)<1.e-5)
        self.assertTrue(flip[0]>.5 and flip[1]<1.e-5 and flip[2]>.5)
        # A constant-in-time area change has vanishing phase. Signed
        # area anchors distinguish this missed component.
        val=torch.ones_like(f)*.178
        a,p,area,_=O.components(val,m,r)
        self.assertTrue(a.abs().max()==0 and p.abs().max()==0)
        torch.testing.assert_close(area[:,:,:2],torch.full_like(area[:,:,:2],.178),atol=1.e-7,rtol=.00001)
        self.assertLess(area[:,:,2:].abs().max(),1.e-7)

    def test_readout(self):
        z=torch.randn(16,75)
        y=torch.randn(16,517)
        for mode in bank.MODES:
            for k in O.RULES:
                torch.manual_seed(194)
                m=O.Reader(mode,fake(mode),k,48,12,2)
                h,c=m.estimate(z)
                a=m(z)
                torch.testing.assert_close(h[:,m.central],a)
                torch.testing.assert_close(m(z[:1]),a[:1],atol=2.e-5,rtol=.0001)
                b=O.other(h[:,:16],a,y[:,:16])
                self.assertEqual(c.shape,(16,12))
                self.assertLessEqual(b.abs().max(),1.)
                c.sum().backward()
                self.assertTrue(all(p.grad is None or name.startswith("cert.") for name,p in m.named_parameters()))
                m.zero_grad(set_to_none=True)
                loss=O.loss(m,z,y,10)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all()for p in m.parameters()))


if __name__=="__main__":unittest.main()
