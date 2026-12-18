"""Synthetic tests for CUDA-event training under a fixed time cap."""
import json
import unittest
from unittest.mock import patch

import torch

from . import clockfit
from .test_net import _data


class Budget(unittest.TestCase):
    def test_level_and_change(self):
        a = torch.tensor([[[1., -1.], [2., 0.]], [[3., 4.], [-2., -1.]]])
        b = torch.tensor([[[2., 0.], [2., 3.]], [[0., 1.], [2., -1.]]])
        delta = ((a[:, 1]-a[:, 0])-(b[:, 1]-b[:, 0])).square().mean(1)
        level = (a-b).square().flatten(1).mean(1)
        expected = ((level+1.e-5).sqrt()+.35*(delta+1.e-5).sqrt()).mean()
        torch.testing.assert_close(clockfit._loss(a,b), expected)
        torch.testing.assert_close(clockfit._rmse(a,b), level.sqrt().mean())

    def test_final_block_and_rate(self):
        self.assertFalse(clockfit._stop([.01]*8, 3.98, 4.))
        self.assertTrue(clockfit._stop([.01]*8, 3.999, 4.))
        self.assertTrue(clockfit._stop([.01]*8, 4., 4.))
        self.assertAlmostEqual(clockfit._rate(0., 4.), .002)
        self.assertAlmostEqual(clockfit._rate(4., 4.), .00005)

    def test_requires_cuda(self):
        x, mask = _data()
        y = torch.zeros(len(x), 2, 100)
        with self.assertRaises(ValueError):
            clockfit.fit("Wave", x, y, x, y, mask, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_rejected_block_excluded(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        x, mask = _data()
        x = x.cuda()
        y = torch.zeros(len(x), 2, 100, device=x.device)
        # Keep actual training and graph replay. Simulate a final device stall
        # to exercise the budget guard independently of the host GPU speed.
        original = torch.cuda.Event
        durations = iter([250.]*15+[350.])

        class Event(original):
            def elapsed_time(self, end_event):
                return next(durations)

        with patch.object(torch.cuda, "Event", Event):
            model, history, info = clockfit.fit("UNet", x[:3], y[:3], x[3:], y[3:],
                                               mask, 1, cap=4., batch=4)
        self.assertEqual(len(history), 8)
        self.assertEqual(info["steps"], 15*16)
        self.assertEqual(info["attempted_steps"], 16*16)
        self.assertEqual(info["seconds"], 3.75)
        self.assertAlmostEqual(info["attempted_seconds"], 4.10)
        self.assertAlmostEqual(info["discarded_seconds"], .35)
        self.assertEqual([c["step"] for c in info["checks"]], [32,64,96,128,160,192,224,240])
        self.assertEqual(min(history), info["best_rmse"])
        self.assertFalse(model.training)
        with torch.no_grad(), torch.backends.cudnn.flags(allow_tf32=False):
            self.assertAlmostEqual(float(clockfit._rmse(model(x[3:]), y[3:])), min(history),
                                   delta=2.e-5)
        json.dumps(info, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
