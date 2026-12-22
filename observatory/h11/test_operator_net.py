"""H11 operator tests on generated inputs only."""
import unittest

import torch

from .operator_net import ARMS, Operator, _inverse


class TestOperator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.num_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.num_threads)

    def setUp(self):
        torch.manual_seed(917)
        x = torch.arange(20)
        points = torch.cartesian_prod(x, x)
        outside = points[((points < 5) | (points >= 15)).any(-1)]
        self.xy = torch.stack([outside[torch.randperm(len(outside))[:15]] for _ in range(4)])
        self.x = torch.randn(4, 5, 15)
        self.prior = torch.randn(4, 2, 100)

    def test_gradient_and_center(self):
        for arm in ARMS:
            model = Operator(arm)
            y = model(self.x, self.xy, self.prior)
            self.assertEqual(y.shape, (4, 2, 100))
            torch.testing.assert_close(y.mean(1), self.prior.mean(1))
            details = model.diagnostics(self.x, self.xy, self.prior)
            self.assertEqual(details["risk"].shape, (4, 100))
            self.assertEqual(details["gate"].shape, (4, 100))
            self.assertEqual(details["mismatch"].shape, (4,))
            self.assertTrue((details["risk"] > 0).all())
            self.assertTrue(all(t.isfinite().all() for t in details.values()))
            if arm == "shrink":
                self.assertTrue((details["gate"] == 0).all())
                self.assertTrue((y.diff(dim=1).abs() <= self.prior.diff(dim=1).abs()+1.e-6).all())
            y.square().mean().backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    self.assertIsNotNone(parameter.grad, (arm, name))
                    self.assertTrue(parameter.grad.isfinite().all(), (arm, name))
            if arm == "full":
                for p in (model.warp[0].weight, model.context[0].weight, model.fuse[0].weight):
                    self.assertGreater(float(p.grad.norm()), 0.)

    def test_probe_excludes_held_out_frame(self):
        model = Operator().double()
        x = self.x.double().requires_grad_()
        prior = self.prior.double()
        a = model.diagnostics(x, self.xy, prior)
        x2 = x.detach().clone()
        x2[:, -1] += torch.randn_like(x2[:, -1])*11
        b = model.diagnostics(x2, self.xy, prior+1.)
        torch.testing.assert_close(a["probe"], b["probe"], rtol=0., atol=0.)
        self.assertGreater(float((a["mismatch"]-b["mismatch"]).abs().max()), .01)
        grad, = torch.autograd.grad(a["probe"].square().sum(), x)
        self.assertEqual(float(grad[:, -1].abs().max()), 0.)
        self.assertGreater(float(grad[:, :-1].abs().max()), .001)
        # Changing the last frame before the upstream five-frame normalizer
        # changes the units. Undo that affine transformation on the increment.
        def recover(q):
            mu = q[:, -1:].mean(2, keepdim=True)
            sd = (q-mu).square().mean((1, 2), keepdim=True).sqrt()
            return model.diagnostics((q-mu)/sd, self.xy, prior)["probe"]*sd[:, 0]
        torch.testing.assert_close(recover(x), recover(x2), atol=1.e-10, rtol=1.e-10)

    @torch.no_grad()
    def test_mixed_layout_permutation_and_batch_independence(self):
        model = Operator().double().eval()
        x, prior = self.x.double(), self.prior.double()
        perm = torch.randperm(15)
        p = model(x, self.xy, prior)
        q = model(x[:, :, perm], self.xy[:, perm], prior)
        torch.testing.assert_close(p, q, rtol=1.e-10, atol=1.e-10)
        for i in range(len(x)):
            single = model(x[i:i+1], self.xy[i], prior[i:i+1])
            torch.testing.assert_close(p[i], single[0])
        torch.testing.assert_close(p+1., model(x+1., self.xy, prior+1.))

    def test_kernel_and_ridge(self):
        model = Operator().double()
        x = self.x.double()
        k, var = model._kernel(x, self.xy)
        self.assertTrue((var>0).all())
        h = k[:, :60]
        torch.testing.assert_close(h, h.transpose(-1, -2))
        self.assertGreater(float(torch.linalg.eigvalsh(h).min()), -1.e-8)
        a = h + .15*model.eye
        inv = _inverse(a, model.eye)
        self.assertLess(float((a @ inv - model.eye).abs().max()), .01)
        stat = Operator("fixed").double()
        s1 = stat._kernel(x, self.xy)[0]
        s2 = stat._kernel(x.flip(1), self.xy)[0]
        torch.testing.assert_close(s1, s2, rtol=0., atol=0.)
        self.assertGreater(float((model._kernel(x.flip(1), self.xy)[0]-k).abs().max()), 1.e-5)

    def test_constant_and_invalid(self):
        m = Operator()
        x = torch.zeros_like(self.x)
        p = torch.ones_like(self.prior)
        y = m(x, self.xy, p)
        torch.testing.assert_close(y, p)
        y.square().sum().backward()
        self.assertTrue(all(t.grad.isfinite().all() for t in m.parameters()))
        with self.assertRaises(ValueError):
            m(x[:, 1:], self.xy, p)
        with self.assertRaises(ValueError):
            m(x, self.xy[:, :-1], p)
        with self.assertRaises(ValueError):
            Operator("unknown")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_graph_training(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x, xy, p = [a.cuda() for a in (self.x, self.xy, self.prior)]
            for arm in ARMS:
                model = Operator(arm).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)

                def step():
                    pred = model(x, xy, p)
                    loss = pred.diff(dim=1).square().mean()
                    loss.backward()
                    return loss

                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    step()
                opt.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    loss = step()
                first = model.fuse[-1].weight.detach().clone()
                for _ in range(3):
                    graph.replay()
                    opt.step()
                stream.synchronize()
                self.assertTrue(loss.isfinite().item())
                self.assertFalse(torch.equal(first, model.fuse[-1].weight))


if __name__ == "__main__":
    unittest.main()
