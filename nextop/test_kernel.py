"""Reference-only kernel calibration, state and leakage tests."""
import unittest

import torch

from . import kernel as k


def example(n=14, labels=16, tokens=12, shared=False, seed=835):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, tokens, 8, generator=g)
    q = torch.rand(n, labels, 2, generator=g)
    if shared:
        q = q[:1].expand_as(q).clone()
    y = torch.cat((q, q.square()), dim=2) * x[:, :, 2].mean(1)[:, None, None]
    return dict(x=x, q=q, y=y, w=torch.full_like(q[:, :, 0], 1./labels),
                xm=torch.ones_like(x[..., 0], dtype=torch.bool),
                cm=torch.ones(n, 4, dtype=torch.bool), sy=torch.empty(n, 0, 32))


def visible(d):
    return {key: t for key, t in d.items() if key != "y"}


class KernelTest(unittest.TestCase):
    def test_press_matches_exact_removal_for_each_regularizer(self):
        rng = torch.Generator().manual_seed(191)
        x = [torch.randn(8, 3, generator=rng, dtype=torch.double) for _ in range(4)]
        gram = k._grams(x, x)
        use = torch.tensor([True, True, False, True, True, False, True, True])
        loo, _, _ = k._driver_maps(gram, use)
        self.assertFalse(loo.diagonal(dim1=-2, dim2=-1).any())
        self.assertFalse(loo[:, :, ~use].any())
        for i in range(len(use)):
            ids = use.clone()
            ids[i] = False
            _, p, a = k._driver_maps(gram, ids)
            expected = (gram[:, i:i+1]@p)[:, 0]+a
            torch.testing.assert_close(loo[:, i], expected, rtol=1.e-7, atol=1.e-8)

    def test_sector_and_object_isolation(self):
        d = example()
        q, y = d["q"].double(), d["y"].double()
        w = d["w"].double()
        _, radial, band = k._blocks(q, w > 0.)
        f = k._features(q, q[0], k.SPATIAL[1])
        n = len(q)
        raw = torch.eye(n, dtype=q.dtype).expand(len(k.DRIVERS), -1, -1)
        for mask in (radial, band):
            weights = w.masked_fill(mask, 0.)
            modified = y.clone()
            modified[mask] += 300.
            modified[0] += 500.
            loo, _, _ = k._driver_maps(raw, weights.sum(1) > 0.)

            def predict(value):
                coef = k._site_fit(f, value, weights, .003)
                return loo[:, 0]@coef.flatten(1)

            torch.testing.assert_close(predict(y), predict(modified), rtol=0., atol=1.e-10)

    def test_convex_bandwidth_selection_and_state_roundtrip(self):
        d = example(shared=True)
        net = k.Kernel(d)
        self.assertEqual(int(net.n_calibration_folds), 3)
        self.assertTrue((net.mixture >= 0.).all())
        torch.testing.assert_close(net.mixture.sum((1, 2)), net.mixture.new_ones((2, 4)))
        self.assertTrue((net.mixture[0]-net.mixture[1]).abs().max() > 1.e-5)
        self.assertTrue(all(torch.isfinite(v).all() for v in net.state_dict().values()))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 0)
        z = visible(example(4, 31, 23, seed=111))
        pred = net(z)
        self.assertEqual(pred.shape, (4, 31, 4))
        other = k.Kernel(dict(d, y=-d["y"]))
        other.load_state_dict(net.state_dict())
        torch.testing.assert_close(other(z), pred)
        self.assertTrue((pred-example(4, 31, 23, seed=111)["y"]).square().mean().sqrt() < .15)

    def test_model_excludes_hidden_labels_and_sensors(self):
        d = example()
        net = k.Kernel(d)
        with self.assertRaises(ValueError):
            net(d)
        with self.assertRaises(ValueError):
            net(dict(visible(d), sy=torch.zeros(len(d["x"]), 1, 1)))
        with self.assertRaises(ValueError):
            k.Kernel(dict(d, sy=torch.ones(len(d["x"]), 1, 1)))
        z = visible(example(3, 23, seed=43))
        one = {name: value[:1] for name, value in z.items()}
        torch.testing.assert_close(net(z)[:1], net(one))
        torch.testing.assert_close(net(dict(z, q=z["q"][:, :5])), net(z)[:, :5])
        order = torch.arange(22, -1, -1)
        shifted = dict(z, q=z["q"][:, order], w=z["w"][:, order])
        torch.testing.assert_close(net(z)[:, order], net(shifted))

    def test_padding_repeated_positions_and_constant_channels(self):
        d = example()
        d["xm"][:, -2:] = False
        d["w"][:, -3:] = 0.
        d["q"][:, 2] = d["q"][:, 1]
        d["y"][:, :, 0] = 1.75
        d["cm"][:, -1] = False
        clean = k.Kernel(d)
        d["x"][:, -2:] = float("nan")
        d["q"][:, -3:] = float("nan")
        d["y"][:, -3:] = float("nan")
        same = k.Kernel(d)
        z = visible(d)
        a, b = clean(z), same(z)
        torch.testing.assert_close(a, b)
        self.assertFalse(b[:, :, -1].any())
        torch.testing.assert_close(a[:, :, 0], torch.full_like(a[:, :, 0], 1.75))

    def test_very_small_panel(self):
        for n in (1, 2):
            d = example(n=n, labels=1, shared=True)
            d["x"].fill_(.5)
            estimate = k.Kernel(d)(visible(example(1, 3)))
            self.assertEqual(estimate.shape, (1, 3, 4))
            self.assertTrue(torch.isfinite(estimate).all())

    def test_ragged_lengths_and_padded_channels(self):
        for width in range(1, 5):
            d = example(n=8, labels=11, tokens=30)
            d["cm"][:, width:] = False
            d["w"][0, 1:] = 0.
            d["xm"][1, 2:] = False
            # Removing the central sector can remove all sites of object 0.
            d["q"][0, 0] = .5
            net = k.Kernel(d)
            z = visible(example(n=3, labels=29, tokens=47, seed=503))
            pred = net(z)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertFalse(pred[..., width:].any())
            self.assertEqual(pred.shape, (3, 29, 4))

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device on this host")
    def test_gpu_cpu_parity(self):
        tr = example(32, 30)
        z = visible(example(8, 42, seed=233))
        device = lambda d: {key: value.cuda() for key, value in d.items()}
        cpu = k.Kernel(tr)(z)
        gpu = k.Kernel(device(tr))(device(z)).cpu()
        torch.testing.assert_close(cpu, gpu, atol=3.e-4, rtol=5.e-4)
