import unittest
import numpy as np
from evolve.panel import MASK
from . import alias


class GeometryTests(unittest.TestCase):
    def test_twins(self):
        result=alias.summary()
        self.assertEqual(result["design_rank"],[1,2])
        self.assertEqual(result["lattice_index"],[3,1])
        self.assertEqual(result["blind_center_cells"],11)
        for task in ("wave","diffusion","advection"):
            self.assertLess(result[task]["observed_max_gap"],1.e-12)
            self.assertGreater(result[task]["shifted_observed_max_gap"],1.)
            self.assertGreater(result[task]["center_minimax_rmse"],.04)

    def test_unobserved_phase(self):
        sites=np.argwhere(MASK)
        u=alias.twins(sites,np.linspace(0,20,81),"wave")
        np.testing.assert_allclose(*u,atol=1.e-12)
        # A finite number of neighboring positions can see the difference.
        v=alias.twins(sites+[1,0],np.linspace(0,20,81),"wave")
        self.assertGreater(abs(v[0]-v[1]).max(),1.7)
