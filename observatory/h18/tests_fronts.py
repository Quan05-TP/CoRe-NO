import unittest
import numpy as np
from . import causal as C


class TestPhase(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(30192)

    def test_fourier(self):
        x=self.rng.normal(size=(7,4,10,10))
        z=C.fronts(x)
        self.assertEqual(z.shape,(7,4,5,4,4))
        self.assertTrue(np.array_equal(z[:,2,3],x[:,:,3,3:7]))
        self.assertTrue(np.array_equal(z[:,1,2],x[:,:,3:7,7]))
        np.testing.assert_allclose(C.phasors(z),np.fft.fft(z,axis=-2)[...,1,:]*.5)
        phase=C.distance_phase(np.repeat(x[None],8,0),x)
        for d in phase:
            self.assertAlmostEqual(d["direction"],1.)
            self.assertAlmostEqual(d["norm_ratio"],1.)
            self.assertAlmostEqual(d["phase_error"],0.)
        p=np.roll(x,1,axis=1)
        for d in C.distance_phase(p[None],x):
            self.assertAlmostEqual(d["direction"],1.)
            self.assertAlmostEqual(d["phase_error"],0.)
            self.assertAlmostEqual(d["synchronous"],0.)

    def test_pi(self):
        x=self.rng.normal(size=(7,4,10,10))
        p=x.copy()
        p[:,:,1:9,1:9]*=-1.
        for d in C.distance_phase(p[None],x):
            op=d["start"]==1
            self.assertAlmostEqual(d["direction"],-1. if op else 1.)
            self.assertAlmostEqual(d["phase_error"],180. if op else 0.)
        for d in C.distance_phase(p[None]*0,x):
            self.assertIsNone(d["phase_error"])

    def test_scales(self):
        x=self.rng.normal(size=(7,5,10,10))
        p=self.rng.normal(size=(3,7,5,10,10))
        g=C.scales(p,x)
        for j in range(3):
            q=g[j::3]
            self.assertAlmostEqual(sum(r["truth_fraction"]for r in q),1.)
            u=x[:,j-3]
            v=p[:,:,j-3]
            self.assertAlmostEqual(sum(r["gain_sse"]for r in q),1.-np.mean((v-u)**2)/np.mean(u**2))
