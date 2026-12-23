import unittest
import torch
import numpy as np
from . import cellwise as W,turnover as T

class Cellwise(unittest.TestCase):
    def test_fourier_mean(self):
        n=48
        b=T.configuration(1,n,n,.025,1.e5,1.,.05)
        xx=torch.arange(n,dtype=torch.float64)*2.*np.pi/n
        for i,j in [(0,1),(6,3),(5,4),(9,12)]:
            u=torch.cos(i*xx[:,None]+.68)*torch.sin(j*xx)
            b.state[:,1]=torch.fft.rfft2(u)
            h=W.frame(n)(b.state).numpy()
            y=(np.arange(20)+.5)/20.
            f=np.cos(i*y[:,None]*2*np.pi+.68)*np.sinc(i/20.)*np.sin(j*np.pi*y)*np.sinc(j/40.)
            np.testing.assert_allclose(h[0]-1.+y,f,rtol=0.,atol=2.e-14)

    def test_discrete_derivative(self):
        c=T.potentials(3,4)
        u=W.normmap(c)
        w=np.random.default_rng(923244).normal(size=len(c))
        w=w/np.linalg.norm(w@u)
        q=W.experiment(48,1,2.e6,1.,.075,c,w,[1.e-6],True)
        self.assertLess(q["1e-06"]["wall"],2.e-14)

    def test_joint(self):
        c=T.potentials(4,6)
        v=W.normmap(c)
        g=[W.matrix(n,1,1.e5,1.,.025,c)for n in (48,60)]
        w,z=W.direction(g,.001,v)
        self.assertAlmostEqual(np.linalg.norm(w@v),1.,places=11)
        d=np.sqrt(z['x']**2+.001**2*(1.+1.e-10*w@w))
        self.assertAlmostEqual(z['y']/d,z['ratio'],places=10)
