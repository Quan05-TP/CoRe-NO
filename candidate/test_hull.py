import unittest
import torch
import numpy as np
from .hull import bounds, simplex
from .swap import losses


class HullTests(unittest.TestCase):
    def test_known_optima(self):
        # Endpoints, an interior solution, and a degenerate segment.
        v = torch.tensor([[[1.,0.],[2.,0.]], [[-1.,0.],[1.,0.]],
                          [[1.,1.],[1.,1.]], [[2.,1.],[-1.,1.]]], dtype=torch.float64)
        y = torch.zeros((4,2),dtype=v.dtype)
        w = torch.full((4,2),.5,dtype=v.dtype)
        l,u = bounds(v,y,w)
        d = 2**-.5
        for z in (l,u):
            torch.testing.assert_close(z,torch.tensor([d,0.,1.,d],dtype=v.dtype))

    def test_project(self):
        q = torch.tensor([[1.,5.,0.],[-1.,-1.,-1.]])
        torch.testing.assert_close(simplex(q),torch.tensor([[0.,1.,0.],[1/3]*3]))

    def test_weight_swaps(self):
        candidates = np.array([[[1.],[0.]], [[0.],[1.]]])
        self.assertEqual(losses(candidates,np.ones((2,1)),np.eye(2)),(0.,1.))
