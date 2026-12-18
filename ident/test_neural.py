"""Synthetic CPU checks for the shared spatial-gap neural baselines."""
import unittest

import torch

from . import neural


def example(side=20):
    generator = torch.Generator().manual_seed(142)
    axis = torch.linspace(-1., 1., side)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    modes = torch.stack([x, y, x*y, x*x-y*y, torch.cos(2.*x)*torch.sin(2.*y)])
    response = torch.einsum("nm,mij->nij", torch.randn(4, 5, generator=generator), modes)
    mask = (torch.maximum(x.abs(), y.abs()) > .5).expand_as(response)
    confidence = torch.rand(response.shape, generator=generator)*mask
    return torch.stack([response*mask, mask.float(), confidence], dim=1), response


class NeuralTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_size_and_center_only_training(self):
        features, target = example()
        keep = features[:, 1] == 0
        self.assertEqual(keep.sum().item(), 400)
        self.assertFalse(features[:, 0][keep].any())
        for name in neural.ARMS:
            with self.subTest(arm=name), torch.random.fork_rng(devices=[]):
                torch.manual_seed(944)
                model = neural.build(name)
                count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                self.assertTrue(150000 <= count <= 250000, count)
                self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
                batch = features.clone().requires_grad_()
                score = model(batch)
                self.assertEqual(score.shape, target.shape)
                self.assertEqual(score.dtype, torch.float32)
                loss = (score[keep]-target[keep]).square().mean()
                loss.backward()
                self.assertGreater(batch.grad[:, 0][~keep].abs().sum().item(), 0.)
                for key, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(torch.isfinite(p.grad).all(), key)
                torch.optim.AdamW(model.parameters(), lr=1.e-4).step()
                self.assertLess((model(features)[keep]-target[keep]).square().mean().item(),
                                loss.item())

    @torch.no_grad()
    def test_reload_and_independent_objects(self):
        x, _ = example()
        for name in neural.ARMS:
            with self.subTest(arm=name):
                model = neural.build(name).eval()
                expected = model(x)
                clone = neural.build(name).eval()
                clone.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(clone(x), expected)
                torch.testing.assert_close(clone(x[[2, 0, 2]]), expected[[2, 0, 2]],
                                           rtol=1.e-4, atol=1.e-5)
                with self.assertRaises(ValueError):
                    model(x[:, :2])

    @torch.no_grad()
    def test_spectral_identity_on_retained_modes(self):
        layer = neural._Spectral(2, 7)
        layer.weight.zero_()
        layer.weight[..., 0].copy_(torch.eye(2))
        phase = 2.*torch.pi*torch.arange(24)/24.
        u, v = torch.meshgrid(phase, phase, indexing="ij")
        retained = torch.stack([torch.sin(u+3.*v), torch.cos(-4.*u+2.*v)])
        extra = torch.cos(10.*u+9.*v)
        torch.testing.assert_close(layer((retained+extra)[None]), retained[None],
                                   atol=5.e-6, rtol=1.e-5)

    @torch.no_grad()
    def test_odd_grid_and_bad_arguments(self):
        x, _ = example(19)
        for name in neural.ARMS:
            self.assertEqual(neural.build(name, 19)(x).shape, (4, 19, 19))
        with self.assertRaises(ValueError):
            neural.build("unsupported")
        with self.assertRaises(ValueError):
            neural.build("MLP", 0)


if __name__ == "__main__":
    unittest.main()
