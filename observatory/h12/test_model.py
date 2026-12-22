"""CPU-only synthetic checks for H12. No files or held-out trajectories."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from observatory import design
from observatory.h11 import policy as old
from . import infer, model, moments, policy, prepare


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Sorted exterior sites, two different geometry IDs in one batch.
        cls.layouts = np.stack([design.SITES[i::20] for i in (1, 7)])
        rng = np.random.default_rng(109)
        raw = rng.normal(size=(4, 5, 15))
        raw[0] = 11.
        z, _, _ = prepare.normalize(raw)
        cls.z = torch.from_numpy(z)
        cls.ids = torch.tensor([0, 1, 1, 0])
        refs = {k: rng.normal(size=(4, 2, 100)).astype("f4") for k in moments.NAMES[:4]}
        cls.prior = torch.from_numpy(refs["SpectralProbe"])
        cls.y = torch.from_numpy(rng.normal(size=(4, 2, 100)).astype("f4"))
        feat = np.empty((4, 16, 16), dtype="f4")
        for j, xy in enumerate(cls.layouts):
            ix = cls.ids.numpy() == j
            feat[ix] = moments.compute(z[ix], xy, {k: v[ix] for k, v in refs.items()})
        cls.feat = torch.from_numpy(feat)
        cls.inputs = (cls.z, cls.ids, cls.prior, cls.feat)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(111)

    def test_modes_match_acquisition_and_conserve_energy(self):
        b = moments.BASIS
        np.testing.assert_allclose(b.T @ b, np.eye(16), atol=2e-15)
        np.testing.assert_allclose(b, policy._modes(), atol=2e-15)
        np.testing.assert_allclose(b[:, 0], 0.25, atol=1e-15)
        np.testing.assert_array_equal(moments.CENTER, [10*i+j for i in range(3, 7) for j in range(3, 7)])
        reader = model.Reader("gain", self.layouts)
        modes = reader.modes(self.prior)
        torch.testing.assert_close(modes, self.feat[:, :, 0])
        delta = self.prior.diff(dim=1)[:, 0, reader.idx]
        torch.testing.assert_close(modes.square().sum(1), delta.square().sum(1))

    def test_patch_changes_only_center_differences(self):
        reader = model.Reader("gain", self.layouts)
        modes = torch.randn(4, 16)
        p = reader.patch(self.prior, modes)
        outside = np.setdiff1d(np.arange(100), moments.CENTER)
        torch.testing.assert_close(p[:, :, outside], self.prior[:, :, outside], atol=0, rtol=0)
        torch.testing.assert_close(p.mean(1), self.prior.mean(1))
        torch.testing.assert_close(reader.modes(p), modes)
        expected = moments.decode(self.prior.numpy(), modes.numpy())
        np.testing.assert_allclose(p.numpy(), expected, atol=1e-6)

    def test_conditional_matches_pixel_predictor(self):
        # Independent route: marginalize in the original pixel coordinates first.
        table, noise, _ = moments.bank()
        for j, xy in enumerate(self.layouts):
            ix = self.ids == j
            params, _ = old._initial(table, noise, xy)
            dx = old._prediction(self.z[ix].numpy(), params)
            f = self.feat[ix].numpy()
            np.testing.assert_allclose(f[:, :, 4] @ moments.BASIS.T, dx, atol=1e-6)
            self.assertTrue(np.all(np.abs(f[:, :, 5:7]) <= np.abs(f[:, :, 4:5])))
            self.assertTrue(np.all((f[:, :, 7:9] >= 0) & (f[:, :, 7:9] <= 1)))
        self.assertEqual(self.feat[0, :, 4:7].abs().sum().item(), 0.)

    def test_gain_equals_reduction_in_squared_error(self):
        a = torch.tensor([[[0., 1., -1., 2., 3.], [0., 2., 1., -2., -3.]]])
        y = torch.tensor([[1., -2.]])
        g = model.score_target(a, y)
        torch.testing.assert_close(g, y[..., None].square() - (y[..., None]-a).square())
        self.assertEqual(g[0, 0].tolist(), [0., 1., -3., 0., -3.])

    def test_gain_routes_by_sign_and_can_abstain(self):
        reader = model.Reader("bank", self.layouts)
        with torch.no_grad():
            for p in reader.parameters():
                p.zero_()
            # Identical inferred target +1 for all actions.
            reader.net[-1].bias[:8] = torch.atanh(torch.tensor(.25))
        f = torch.zeros_like(self.feat)
        f[..., -1] = 1.
        f[:, 0, :2] = torch.tensor([1., -1.])
        f[:, 1, :7] = -1.
        pred, d = reader.decide(self.z, self.ids, f)
        torch.testing.assert_close(d["mix"].sum(-1), d["confidence"])
        self.assertTrue((d["mix"] >= 0).all())
        self.assertTrue((pred[:, 0] > .98).all())
        self.assertTrue((d["confidence"][:, 1] < .03).all())
        self.assertTrue((pred[:, 2:] == 0).all())
        self.assertTrue((d["candidates"][..., -1] == 0).all())

    def test_gain_loss_and_proposal_gradient(self):
        reader = model.Reader("gain", self.layouts)
        p, d = reader(*self.inputs)
        a = d["candidates"].detach()
        y = reader.modes(self.y)[..., None]
        scale = d["scale"]
        self.assertTrue((scale >= .005).all())
        gain = (y.square() - (y-a).square()) / scale.square()
        weight = (a.abs()/scale).clamp(.015, 1.)
        reg = F.smooth_l1_loss(d["gain"], gain.clamp(-8., 8.))
        sign = F.binary_cross_entropy_with_logits(d["sign"], (gain > 0).float(), weight=weight)
        expected = model.criterion(p, self.y) + .06*(reg + .3*sign)
        actual = reader.loss(*self.inputs, self.y)
        torch.testing.assert_close(actual, expected)
        # A mistaken gradient through the realized gain changes the proposal update.
        kernel = tuple(reader.kernel.parameters())
        ref = torch.autograd.grad(expected, kernel)
        got = torch.autograd.grad(actual, kernel)
        self.assertGreater(sum(x.abs().sum().item() for x in got), 0.)
        for x, y in zip(got, ref):
            torch.testing.assert_close(x, y)

    @torch.no_grad()
    def test_deployment_keeps_unconditional_update_and_corrects_mixture_gain(self):
        reader = model.Reader("gain", self.layouts).eval()
        p, d = reader(*self.inputs)
        ratio = torch.tensor([0., 1., 1.01, 2.])
        for selected in (True, False):
            values, risk = infer.outputs(reader, self.inputs, ratio, selected, diag=True)
            torch.testing.assert_close(values["Updated"], p)
            chosen = p if selected else self.prior
            torch.testing.assert_close(values["Selected"], chosen)
            torch.testing.assert_close(values["Guard"][:2], chosen[:2])
            torch.testing.assert_close(values["Guard"][2:], self.prior[2:])
            # A blend's quadratic cost is the square of its combined amplitude.
            cross = d["gain"] * d["scale"].square() + d["candidates"].square()
            estimate = (cross * d["mix"]).sum(2) - reader.modes(p).square()
            torch.testing.assert_close(risk["estimate"], estimate)

    @torch.no_grad()
    def test_unrelated_histories_do_not_change_predictions(self):
        reader = model.Reader("gain", self.layouts).eval()
        p, d = reader(*self.inputs)
        for i in range(len(self.z)):
            one, details = reader(*(x[i:i+1] for x in self.inputs))
            torch.testing.assert_close(one, p[i:i+1])
            torch.testing.assert_close(details["mix"], d["mix"][i:i+1])

    def test_all_arms_mixed_layout_forward_and_backward(self):
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                reader = model.Reader(arm, self.layouts)
                p, d = reader(*self.inputs)
                self.assertEqual(p.shape, self.y.shape)
                self.assertTrue(torch.isfinite(p).all())
                loss = reader.loss(*self.inputs, self.y)
                self.assertTrue(torch.isfinite(loss))
                if arm in model.NEURAL or arm == "direct":
                    torch.testing.assert_close(loss, model.criterion(p, self.y))
                if arm not in model.NEURAL:
                    torch.testing.assert_close(reader.modes(p), (d["candidates"] * d["mix"]).sum(-1))
                loss.backward()
                grads = [t.grad for t in reader.parameters() if t.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(g.abs().max() > 0 for g in grads))


if __name__ == "__main__":
    unittest.main()
