"""Synthetic matched-draw and replay checks for chronological controls."""
import unittest
from unittest.mock import patch
import warnings

import torch

from . import neural, optimize


def _data(t, device="cpu"):
    gen = torch.Generator().manual_seed(813)
    mask = torch.zeros(20, 20, dtype=torch.bool)
    mask[:5, :75//t//5] = True
    x = torch.randn(36,t,20,20,generator=gen).masked_fill_(~mask, 0.).to(device)
    y = torch.randn(36,100,generator=gen).to(device)
    return x[:28],y[:28],x[28:],y[28:],mask


class MatchedFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_exact_updates_and_checkpoint(self):
        class Counter(torch.optim.AdamW):
            calls = 0

            def step(self, *args, **kwargs):
                Counter.calls += 1
                return super().step(*args, **kwargs)

        data = _data(1)
        with patch.object(torch.optim, "AdamW", Counter):
            model,h = optimize.fit("MLP", *data, 41, steps=19, batch=4, skip=False)
        self.assertEqual(Counter.calls,19)
        self.assertEqual(len(h),8)
        self.assertFalse(model.training)
        self.assertFalse(model.skip.item())
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with torch.no_grad():
            score = (model(data[2])-data[3]).square().mean(1).sqrt().mean()
        self.assertAlmostEqual(float(score),min(h),places=6)
        _,other = optimize.fit("MLP", *data, 41, steps=19, batch=4, skip=False, graph=False)
        self.assertEqual(other,h)

    def test_shapes(self):
        data = _data(3)
        with self.assertRaises(ValueError):
            optimize.fit("UNet", *data, 83, steps=7)
        with self.assertRaises(ValueError):
            optimize.fit("MLP", *data, 83, batch=0)
        with self.assertRaises(ValueError):
            optimize.fit("FNO", data[0], data[1][:,:99], *data[2:], 17, steps=9)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_replay(self):
        data = _data(3, "cuda")
        for arm in neural.ARMS:
            with self.subTest(arm=arm), warnings.catch_warnings():
                warnings.filterwarnings("error", message="CUDA graph capture failed.*")
                m, a = optimize.fit(arm, *data, 17, steps=39, batch=8)
                other, b = optimize.fit(arm, *data, 17, steps=39, batch=8, graph=False)
                self.assertEqual(len(a),8)
                torch.testing.assert_close(torch.tensor(a),torch.tensor(b),rtol=2.e-4,atol=5.e-5)
                with torch.no_grad():
                    z = m(data[2])
                    self.assertAlmostEqual(float((z-data[3]).square().mean(1).sqrt().mean()),
                                           min(a), places=5)
                    torch.testing.assert_close(z,other(data[2]),rtol=.005,atol=.003)
