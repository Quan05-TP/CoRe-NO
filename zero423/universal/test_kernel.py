"""CPU checks for sparse-source product regression."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

if __package__:
    from .kernel import Kernel
else:
    from kernel import Kernel


def setUpModule():
    before = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, before)
    torch.set_num_threads(1)


def _case(fixed=True, task='CH', masked=False):
    rng = np.random.default_rng(74)
    n, m = 48, 12 if fixed else 3
    x = np.zeros((n, 16, 10), 'f')
    x[:, :, 0] = np.linspace(0, 1, 16)
    x[:, :, 2] = rng.normal(size=(n, 1))
    x[:, :, 8:] = rng.normal(size=(n, 1, 2))
    q = rng.random((m, 2) if fixed else (n, m, 2)).astype('f')
    if not fixed:
        q[:, :, 0] = .5
    mask = None
    if masked:
        mask = np.ones((n, m), bool)
        mask[::2, 1] = False
    y = (x[:, :1, 2:3]+q[..., 1:]).astype('f')
    return SimpleNamespace(name='train', task=task, n=n, q=q, y=y, mask=mask,
                           observations=lambda s: x[s], ym=np.zeros(1), ys=np.ones(1),
                           groups=np.arange(n)//2)


class TestKernel(unittest.TestCase):
    def test_chunking_and_trend(self):
        for fixed in (True, False):
            with self.subTest(aligned=fixed):
                tr = _case(fixed)
                model = Kernel(tr, 'cpu').eval()
                x = torch.tensor(tr.observations(slice(0, 6)))
                q = torch.rand(6, 4096, 2, generator=torch.Generator().manual_seed(17))
                if not fixed:
                    q[..., 0] = .5
                out = model(x, q)
                self.assertEqual(out.shape, (6, 4096, 1))
                torch.testing.assert_close(out[:, :9], model(x, q[:, :9], {}))
                self.assertLess((out - x[:, :1, 2:3] - q[..., 1:]).abs().mean().item(), .075)

    def test_inactive_sensor_payload(self):
        for task, col in [('AR', 8), ('AA', 8), ('AG', 8), ('CH', -1)]:
            with self.subTest(task=task):
                tr = _case(task=task)
                model = Kernel(tr, 'cpu', response=False)
                x = tr.observations(slice(None))
                q = torch.tensor(tr.q)[None].expand(5, -1, -1)
                out = model(torch.tensor(x[:5]), q)
                x[..., col] = 1.e8
                torch.testing.assert_close(model(torch.tensor(x[:5]), q), out, atol=0, rtol=0)
                refit = Kernel(tr, 'cpu', response=False)
                torch.testing.assert_close(refit(torch.tensor(x[:5]), q), out, atol=0, rtol=0)

    def test_mask_and_no_validation_fit(self):
        tr = _case(False, masked=True)
        before = Kernel(tr, 'cpu')
        tr.y[~tr.mask] = 1.e8
        tr.q[~tr.mask] = -100
        after = Kernel(tr, 'cpu')
        torch.testing.assert_close(before.coef, after.coef, atol=0, rtol=0)
        tr.name = 'val'
        with self.assertRaises(ValueError):
            Kernel(tr, 'cpu')

    def test_same_driver_and_interpolated_source_coordinates(self):
        tr = _case()
        auto = Kernel(tr, 'cpu')
        idw = Kernel(tr, 'cpu', spatial='idw')
        self.assertEqual(idw.kernels, ['idw'])
        torch.testing.assert_close(auto.coef, idw.coef, atol=0, rtol=0)
        x = torch.tensor(tr.observations(slice(0, 4)))
        q = torch.tensor(tr.q)[None].expand(len(x), -1, -1)
        torch.testing.assert_close(auto(x, q), idw(x, q))
        with self.assertRaises(ValueError):
            Kernel(_case(False), 'cpu', spatial='idw')


if __name__ == '__main__':
    unittest.main()
