"""Synthetic tests of fixed-mask temporal controls and CUDA graph capture."""
import unittest

import torch

from ident.classical import _harmonic
from . import neural


def _example(t):
    mask = torch.zeros(20, 20, dtype=torch.bool)
    mask[::2, ::2] = True
    mask[5:15, 5:15] = False
    if t == 3:
        ids = mask.flatten().nonzero().flatten()
        mask.zero_()
        mask.flatten()[ids[::3][:25]] = True
    x = torch.randn((3, t, 20, 20), generator=torch.Generator().manual_seed(411))
    return x, mask


class TemporalControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    def test_mask_and_gradients(self):
        for t in (1, 3):
            inputs, mask = _example(t)
            x = inputs.masked_fill(~mask, float("nan")).requires_grad_()
            for arm in neural.ARMS:
                with self.subTest(arm=arm, frames=t):
                    torch.manual_seed(172)
                    model = neural.build(arm, t, mask)
                    n = sum(p.numel() for p in model.parameters())
                    self.assertTrue(100000 <= n <= 220000, n)
                    x.grad = None
                    pred = model(x)
                    self.assertEqual(pred.shape, (len(x), 100))
                    self.assertEqual(pred.dtype, torch.float32)
                    self.assertTrue(pred.isfinite().all())
                    pred.square().mean().backward()
                    self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                        for p in model.parameters()))
                    self.assertFalse(x.grad[:, :, ~mask].any())
                    self.assertTrue((x.grad.abs().sum((0, 2, 3)) > 0).all())
                    with torch.no_grad():
                        torch.testing.assert_close(model(inputs), pred)
                        clone = neural.build(arm, t, mask, skip=False)
                        clone.load_state_dict(model.state_dict())
                        torch.testing.assert_close(clone(x[[2, 0]]), pred[[2, 0]],
                                                   rtol=1.e-4, atol=2.e-5)

    @torch.no_grad()
    def test_last_frame_skip_and_harmonic_map(self):
        for t in (1, 3):
            x, mask = _example(t)
            ids = mask.flatten().nonzero().flatten()
            center = torch.arange(400).view(20, 20)[5:15, 5:15].flatten()
            reference = x[:, -1, mask]@_harmonic(ids, center).float()
            for arm in neural.ARMS:
                m = neural.build(arm, t, mask)
                torch.testing.assert_close(m.lift[:, ids], torch.eye(len(ids)))
                torch.testing.assert_close(m.lift.sum(0), torch.ones(400))
                for p in m.parameters():
                    p.zero_()
                torch.testing.assert_close(m(x), reference)
                m.skip.zero_()
                torch.testing.assert_close(m(x), torch.zeros_like(reference))

    def test_bad_inputs(self):
        x, mask = _example(3)
        with self.assertRaises(ValueError):
            neural.build("MLP", 2, mask)
        with self.assertRaises(ValueError):
            neural.build("FNO", 3, ~mask)
        with self.assertRaises(ValueError):
            neural.build("UNet", 3, mask.float())
        with self.assertRaises(ValueError):
            neural.build("ConvGRU", 3, mask)(x[:, :1])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_graph_capture_and_replay(self):
        x, mask = _example(3)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for arm in neural.ARMS:
                model = neural.build(arm, 3, mask).cuda()
                buf = x.cuda()
                for _ in range(3):
                    model.zero_grad(set_to_none=True)
                    model(buf).square().mean().backward()
                graph = torch.cuda.CUDAGraph()
                model.zero_grad(set_to_none=True)
                with torch.cuda.graph(graph, stream=stream):
                    y = model(buf)
                    y.square().mean().backward()
                buf.neg_()
                graph.replay()
                with torch.no_grad():
                    torch.testing.assert_close(model(buf), y, rtol=1.e-4, atol=1.e-5)
                    self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
        stream.synchronize()


if __name__ == "__main__":
    unittest.main()
