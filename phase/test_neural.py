"""Synthetic checks of phase initialization, symmetry and graph replay."""
import unittest

import torch

from evolve import clockfit, dispersion, panel
from . import neural


def _example():
    mask = torch.as_tensor(panel.MASK)
    obs = torch.randn((6, 5, 20, 20), generator=torch.Generator().manual_seed(20))
    return obs*mask, mask


class PhaseModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_initial_prior(self):
        x, mask = _example()
        x[0] = 0.
        x[1] = 3.*mask
        expected, _ = dispersion.predict(x.numpy())
        y = neural.build("Phase", mask)(x)
        self.assertEqual(y.shape, (len(x), 2, 100))
        torch.testing.assert_close(y, torch.from_numpy(expected).float(),
                                   rtol=1.e-5, atol=5.e-6)

    @torch.no_grad()
    def test_symmetry_and_temporal_ablation(self):
        x, mask = _example()
        torch.manual_seed(171)
        phase = neural.build("Phase", mask)
        bag = neural.build("Bag", mask)
        phase.head.weight.normal_(std=.2)
        phase.head.bias.normal_(std=.2)
        bag.load_state_dict(phase.state_dict())
        self.assertEqual(sum(p.numel() for p in phase.parameters()),
                         sum(p.numel() for p in bag.parameters()))
        reordered = x[:, [1, 2, 0, 3, 4]]
        torch.testing.assert_close(bag(x), bag(reordered))
        self.assertGreater(float((phase(x)-phase(reordered)).abs().mean()), .001)
        for model in (phase, bag):
            y = model(x)
            torch.testing.assert_close(model(-x), -y)
            torch.testing.assert_close(model(x+2.*mask), y+2., atol=1.e-5, rtol=1.e-5)
            torch.testing.assert_close(model(x[[5, 0]]), y[[5, 0]], atol=1.e-5, rtol=1.e-5)

    def test_ties(self):
        raw = torch.eye(15)[:5][None].clone()
        raw[:, -1] = 0.
        a = neural._bag(raw)
        b = neural._bag(raw[:, [1, 3, 2, 0, 4]])
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[:, 0], raw[:, :4].mean(1))

    def test_only_sensor_gradients(self):
        x, mask = _example()
        for arm in neural.ARMS:
            model = neural.build(arm, mask)
            with torch.no_grad():
                model.head.weight.normal_(std=.1)
            hidden = x.masked_fill(~mask, float("nan")).requires_grad_()
            pred = model(hidden)
            torch.testing.assert_close(pred, model(x))
            clockfit._loss(pred, torch.ones_like(pred)).backward()
            self.assertFalse(hidden.grad[:, :, ~mask].any())
            self.assertTrue((hidden.grad.abs().sum((0, 2, 3)) > 0).all())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                for p in model.parameters()))

    def test_invalid_panel(self):
        x, mask = _example()
        with self.assertRaises(ValueError):
            neural.build("Phase", ~mask)
        with self.assertRaises(ValueError):
            neural.build("Set", mask)
        with self.assertRaises(ValueError):
            neural.build("Bag", mask)(x[:, 1:])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_graph_replay(self):
        x, mask = _example()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for arm in neural.ARMS:
                model = neural.build(arm, mask).cuda()
                buf = x.cuda()
                target = torch.ones(len(x), 2, 100, device="cuda")
                for _ in range(3):
                    model.zero_grad(set_to_none=True)
                    clockfit._loss(model(buf), target).backward()
                model.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = model(buf)
                    clockfit._loss(y, target).backward()
                buf.neg_()
                graph.replay()
                with torch.no_grad():
                    torch.testing.assert_close(model(buf), y, rtol=1.e-4, atol=1.e-5)
                    self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
        stream.synchronize()


if __name__ == "__main__":
    unittest.main()
