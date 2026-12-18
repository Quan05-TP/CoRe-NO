import unittest
import torch
from . import fair


class Constant(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self,x):
        return x+self.p


class Fair(unittest.TestCase):
    def test_checkpoint_zero(self):
        x = torch.ones(3,2,100)
        for first, second, winner in ((0.,1.,0),(2.,0.,1),(0.,0.,0)):
            _, k, scores = fair.choose(Constant(first),Constant(second),x,x)
            self.assertEqual(k,winner)
            self.assertEqual(scores[k],0.)

    def test_common_start(self):
        torch.set_num_threads(1)
        q = torch.randn(2,5,20,20, generator=torch.Generator().manual_seed(8))
        with torch.no_grad():
            ref = fair.build("Observer", fair.panel.MASK)(q)
            for a in fair.ARMS:
                v = fair.build(a,fair.panel.MASK)(q)
                torch.testing.assert_close(v,ref,atol=1e-6,rtol=1e-5)
