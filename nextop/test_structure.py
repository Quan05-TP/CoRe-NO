import unittest
import torch

from . import structure
from .test_flow import _cylinder, _air
from .test_mesh import _batches, _toy
from .test_variational import manufactured


class DispatchTest(unittest.TestCase):
    def test_structures(self):
        panels = [(_cylinder()[0], 'Flow'), (_air()[0], 'Flow'),
                  (_batches(*_toy())[0], 'Continuity')]
        for c in (1, 2):
            d = manufactured(c)
            d.update(mask=torch.empty(0), tm=torch.zeros(1), ctx=torch.zeros(1))
            panels.append((d, 'WeakModes'))
        for batch, route in panels:
            self.assertEqual(structure.choose(batch), route)
            self.assertEqual(structure.choose(dict(batch, y=None)), route)
            with self.assertRaises(ValueError):
                structure.choose(dict(batch, sy=torch.ones(1)))

    def test_unknown(self):
        batch = _cylinder()[0]
        batch['x'][:, :, 3] = .5
        with self.assertRaises(ValueError):
            structure.choose(batch)
