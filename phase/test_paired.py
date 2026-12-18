"""The paired geometry must stay outside the blind region and bind every prior."""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from evolve import panel
from . import paired


class Geometry(unittest.TestCase):
    def test_readings(self):
        mask = paired.sites()
        self.assertFalse(np.array_equal(mask, panel.MASK))
        self.assertEqual(mask.sum(), 15)
        self.assertFalse(mask[5:15, 5:15].any())
        inner = mask.copy()
        inner[:4] = inner[16:] = False
        inner[:, :4] = inner[:, 16:] = False
        self.assertEqual(inner.sum(), 8)
        distances = np.abs(np.argwhere(mask & ~inner)[:, None] - np.argwhere(inner)).sum(2)
        self.assertTrue(np.all((distances == 2).sum(1) == 1))

    def test_fresh_process(self):
        subprocess.run([sys.executable, "-B", "-c", """
from phase import paired
paired.setup()
import torch
import numpy as np
from evolve import dispersion, panel
from phase import prior, worker
torch.set_num_threads(1)
x = torch.randn(4, 5, 20, 20, generator=torch.Generator().manual_seed(28))
expected = dispersion.predict(x.numpy())[0]
with torch.no_grad():
    for arm in worker.ARMS:
        model = prior.build(arm, panel.MASK).eval()
        y = model(x)
        torch.testing.assert_close(y, model(x*torch.as_tensor(panel.MASK)))
        if arm != 'Bag':
            np.testing.assert_allclose(y.numpy(), expected, atol=1.e-5)
"""], check=True, cwd=Path(__file__).resolve().parents[1])
