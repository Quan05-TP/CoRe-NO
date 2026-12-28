"""Checks use separate historical coefficients and a different perturbation."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import layer as L
from parity52.layer import Solver


class Numerical(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    @patch("reach53.layer.parameters",side_effect=lambda k:(50000,1.,5136+k))
    def test_sign_scale_and_velocity(self,stub):
        ref=Solver(96,50000,1.)
        a=ref.initial(5136)
        core=L.Layer(96,[0,1],"cpu")
        b=core.initial()
        np.testing.assert_allclose(a,b[0].numpy(),atol=1.e-13,rtol=1.e-11)
        for i in range(12):
            a=ref.step(a,.005)
            b=core.step(b)
        np.testing.assert_allclose(a,b[0].numpy(),atol=1.e-12,rtol=1.e-11)
        temp,wall,tail=core.diagnostics(b)
        self.assertLess(float(wall.max()),1.e-12)
        np.testing.assert_allclose(temp[:,:,0].numpy(),1.)
        np.testing.assert_allclose(temp[:,:,-1].numpy(),0.,atol=1.e-12)

    def test_temporal_support(self):
        w=np.asarray(L.TICKS)[:,None,None]*np.ones((1,96,49))
        count=0
        for x,t in L.blocks(w):
            np.testing.assert_array_equal(x[:,0,0]/20.,t)
            self.assertEqual(len(t),11)
            self.assertAlmostEqual(float(np.std(np.diff(t))),0.)
            count+=1
        self.assertEqual(count,9)


if __name__=="__main__":unittest.main()
