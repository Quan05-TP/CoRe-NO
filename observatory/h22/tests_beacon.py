import torch
import unittest
from . import beacon as L,bank as B
from ..h15.source import norm

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(748)
    def test_steps(self):
        for mode in B.MODES:
            a=B.geometry(mode)[0]
            x,y,z,t,d=L.edges(a,8 if mode=="Twelve"else 4)
            for j in range(x.shape[1]):
                ix=torch.where(x[:,j]!=0)[0]
                self.assertEqual(len(ix),2)
                w,v=a[ix]
                self.assertTrue((w[:2]==v[:2]).all())
                self.assertEqual(abs(w[2]-v[2]),d[j])
                self.assertEqual(.5*(w[2]+v[2]),t[j])
            torch.testing.assert_close(torch.tensor(a[:,2],dtype=x.dtype)@x,torch.ones_like(t))
            torch.testing.assert_close(torch.tensor(a[:,0],dtype=x.dtype)@x,torch.zeros_like(t))
    def test_dictionary(self):
        plan=B.geometry("Thermal1Now")[0]
        m=L.Phases(plan,4,24,"Registered",12)
        m.shift.data.normal_()
        m.exchange.data.normal_()
        x=torch.randn(5,75)
        w,l,_,_=m.spectrum()
        u=x@m.difference
        u=u/(L.rms(u)+.00002)
        phi=m.depth[...,None]*l-m.tick[:,None]*w
        H=torch.exp(1j*phi)*torch.sinc(m.dt[:,None]*w/(2.*L.math.pi))*m.transverse
        z=torch.einsum("bt,gtk->bgk",u.to(H.dtype),H)
        z=torch.view_as_real(z)
        z=z/(.23+L.rms(z.flatten(2)).unsqueeze(-1))
        torch.testing.assert_close(z,m.acquire(x),atol=1.e-6,rtol=1.e-5)
        a=m.dictionary()
        self.assertTrue(torch.isfinite(a).all())
        m.action="Rigid"
        coeff=m.dictionary().view(12,2,5,10,10)
        w,l,s,cor=m.spectrum()
        i,j=2,7
        t,d=m.clock[i],m.range[j]
        norm=torch.exp(-.5*((s*d)**2+(.057*t)**2+2.*cor*s*d*.057*t))*torch.sinc(w/(2.*L.math.pi))
        q=torch.exp(1j*(w*t-l*d))*norm
        expected=m.basis*q[:,None]/(12.**.5)
        torch.testing.assert_close(expected,coeff[:,0,i,:,j]-1j*coeff[:,1,i,:,j])
    def test_model(self):
        for mode in B.MODES:
            x=torch.randn(32,75)
            y=torch.randn(32,516)
            z,s=norm(x)
            m=L.Model(mode,[(x,y[:,:16])],h=48,k=16,depth=2)
            a=m(z)
            torch.testing.assert_close(m(z[5:6]),a[5:6],atol=2.e-6,rtol=1.e-5)
            r=L.objective(m,z,y,16)
            r.backward()
            self.assertTrue(torch.isfinite(r))
            self.assertFalse(any(p.grad is None or not torch.isfinite(p.grad).all()for p in m.parameters()))
            for k in ("Reverse","NoClock","Counter","Unlinked","FreeClock","HalfTurn"):
                m.map.action=k
                self.assertFalse(torch.allclose(m(z),a))
