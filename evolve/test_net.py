"""Synthetic fixed-panel checks. No data files required."""
import unittest

import torch

from . import net


def _data():
    mask = torch.zeros(20, 20, dtype=torch.bool)
    mask[::5, ::5] = True
    mask[5:15, 5:15] = False
    mask[4, 7:10] = True
    x = torch.randn(4, 5, 20, 20, generator=torch.Generator().manual_seed(137))
    x = x-x[:, -1, mask].mean(1)[:, None, None, None]
    return x, mask


class Generators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_equal_size_and_order_control(self):
        raw, mask = _data()
        perm = raw[:, [3, 1, 0, 2, 4]]
        torch.manual_seed(997)
        ordered, control = [net.build(a, mask) for a in ("Wave", "Set")]
        control.load_state_dict(ordered.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(control(raw), control(perm), rtol=1.e-5, atol=1.e-6)
            self.assertGreater(float((ordered(raw)-ordered(perm)).abs().mean()), 1.e-4)
            a = net._features(raw[:, :, mask], True)
            b = net._features(-raw[:, :, mask], True)
            torch.testing.assert_close(a, -b)
            self.assertLessEqual(float(a[:, 1:].abs().max()), 1.5)

    def test_bounded_innovations(self):
        x, mask = _data()
        x[:, 2, mask] = 1.e5
        model = net.build("Wave", mask)
        with torch.no_grad():
            y = model(x)
            anchor = (x[:, -1, mask]@model.lift).view(-1, 20, 20)[:, 5:15, 5:15].flatten(1)
            self.assertTrue(y.isfinite().all())
            self.assertLessEqual(float((y[:, 0]-anchor).abs().max()), 5.00001)
            self.assertLessEqual(float((y[:, 1]-y[:, 0]).abs().max()), 3.00001)

    def test_visibility_and_gradients(self):
        x, mask = _data()
        hidden = x.masked_fill(~mask, float("nan")).requires_grad_()
        for arm in net.ARMS:
            with self.subTest(arm=arm):
                torch.manual_seed(42)
                model = net.build(arm, mask)
                self.assertTrue(70000 < sum(p.numel() for p in model.parameters()) < 100000)
                torch.testing.assert_close(model.lift.sum(0), torch.ones(400))
                torch.testing.assert_close(model.lift[:, model.ids], torch.eye(15))
                hidden.grad = None
                y = model(hidden)
                self.assertEqual(y.shape, (len(x), 2, 100))
                self.assertEqual(y.dtype, torch.float32)
                self.assertTrue(y.isfinite().all())
                y.square().mean().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in model.parameters()))
                self.assertFalse(hidden.grad[:, :, ~mask].any())
                self.assertTrue((hidden.grad.abs().sum((0, 2, 3)) > 0).all())
                with torch.no_grad():
                    torch.testing.assert_close(model(x[[2, 0]]), y[[2, 0]], rtol=1.e-4, atol=2.e-5)

    def test_invalid_inputs(self):
        x, mask = _data()
        with self.assertRaises(ValueError):
            net.build("Wave", mask.float())
        with self.assertRaises(ValueError):
            net.build("Set", mask)(x[:, :3])
        with self.assertRaises(ValueError):
            net.build("RNN", mask)
        mask[0, 0] = False
        with self.assertRaises(ValueError):
            net.build("UNet", mask)
        mask[6, 6] = True
        with self.assertRaises(ValueError):
            net.build("FNO", mask)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_replay(self):
        x, mask = _data()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for arm in net.ARMS:
                with self.subTest(arm=arm):
                    model = net.build(arm, mask).cuda()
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
