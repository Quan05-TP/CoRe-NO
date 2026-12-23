import unittest
import numpy as np
import torch
from . import modes,geometry
from ..h15 import reader


class TestTransfer(unittest.TestCase):
    def test_quadrature(self):
        # Independently compute a weighted least squares solution.
        for name,plan in geometry.PLACES.items():
            g=reader.group(name)
            A,T=modes.basis(plan,g,48)
            q=modes.waves(48)
            self.assertTrue(torch.isfinite(A).all()and torch.isfinite(T).all())
            self.assertLess(float(A.sum(-1).abs().max()),2.e-6)
            xy=plan[:,:2]-9.5
            i,j=modes.adjacent(plan)
            x=np.column_stack((xy,plan[:,2]))
            w=np.exp(-.04*(xy[i,1]+4.5)**2+.043*x[i,2])/(1+.33*(x[i,2]-x[j,2]))**2
            for k in (0,11,22,33):
                target=np.stack((np.cos(x@q[k]),np.sin(x@q[k])),1)
                b=target[i]-target[j]
                G=b.T@(w[:,None]*b)
                r=.012+.036*np.trace(G)
                np.testing.assert_allclose(A[0,k].numpy()@target,np.linalg.solve(G+np.eye(2)*r,G),
                                           atol=2.e-6)
                delta=modes.harmonic(np.array([[-4.5,-4.5,2.],[-4.5,-4.5,1.]]),q)
                np.testing.assert_allclose(delta[0,k]-delta[1,k],T[k,:,400].numpy(),atol=1.e-7)
    def test_common(self):
        for plan in geometry.PLACES.values():
            self.assertEqual(len(plan),75)
            self.assertEqual(len(np.unique(plan,axis=0)),75)
        x=np.arange(15*400).reshape(1,15,20,20)
        a=geometry.histories(x[:,:13])
        b=geometry.gather({j:torch.tensor(x[:,12-j])for j in (*geometry.LAGS,-1,-2)})
        for k,d in a.items():np.testing.assert_equal(d,b[k].numpy())
    def test_transfer(self):
        for name,plan in geometry.PLACES.items():
            g=reader.group(name)
            x=torch.randn(3,75)
            h=torch.randn(3,g,192)
            s=torch.ones(3,1,1)
            sign=torch.ones(g)
            m=modes.Signal(plan,g,192,48,"Strict")
            c=m.coefficients(h,x,s,sign)
            self.assertEqual(c.shape,(3,g,96))
            self.assertTrue(torch.isfinite(c).all())
            torch.testing.assert_close(c,-m.coefficients(h,-x,s,sign))
            self.assertLess(float(m.coefficients(h,x*0,s,sign).abs().max().detach()),1.e-6)
            self.assertFalse(torch.equal(c,m.coefficients(h,x,s,sign,"no_transfer")))
            self.assertFalse(torch.equal(c,m.coefficients(h,x,s,sign,"no_turn")))
            self.assertFalse(m.coefficients(h,x,s,sign,"prior").any())

if __name__=="__main__":unittest.main()
