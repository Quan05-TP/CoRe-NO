"""Numerical regressions for the mixed neural and Gaussian QPE path."""
import unittest

import torch

from .qpe import QPE
from .test_qpe import batch


class PosteriorPrecision(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(447)

    def test_repeated_confident_readings(self):
        # A nearly rank-one sensor with repeated vector histories in one leaf
        # defeated FP32 and the direct FP64 subtraction A - H J A.
        model = QPE(width=32).eval()
        with torch.no_grad():
            model.sensors.weight.zero_()
            bias = model.sensors.bias.reshape(model.k, 32, model.d + 2)
            bias[..., :model.d] = 30.
            bias[..., -2] = 0.
            bias[..., -1] = -25.
        b = batch(candidates=16)
        b["sx"].fill_(.1)
        b["mask"].fill_(True)
        b["tm"].fill_(True)
        b["sy"].fill_(.4)
        out = model(b)
        for name in ("gain", "mean", "var"):
            self.assertEqual(out[name].dtype, b["x"].dtype)
            self.assertTrue(torch.isfinite(out[name]).all())
        nll = out["nll"](torch.randn_like(out["mean"]))
        self.assertEqual(nll.dtype, torch.float64)
        loss = out["mean"].square().mean() + .1*nll + out["gain"].mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in (model.force, model.sensors, model.queries, model.calibration[-1]):
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_full_double_reference(self):
        import copy
        model = QPE(width=32).eval()
        reference = copy.deepcopy(model).double()
        b = batch(candidates=16)
        b["tm"][:, 1:] = False
        b["tm"][:, 0] = True
        b["mask"][:, 0] = True
        b["sy"][:, :, 1:] = float("nan")
        bb = {k: (v.double() if v.is_floating_point() else v) for k, v in b.items()}
        out, ref = model(b), reference(bb)
        target = torch.randn_like(out["mean"])
        for name in ("gain", "mean", "var"):
            torch.testing.assert_close(out[name].double(), ref[name], atol=1e-5, rtol=1e-4)
        nll, expected = out["nll"](target), ref["nll"](target.double())
        torch.testing.assert_close(nll, expected, atol=1e-5, rtol=1e-4)
        nll.backward()
        expected.backward()
        for layer, other in ((model.force, reference.force), (model.sensors, reference.sensors),
                             (model.queries, reference.queries)):
            torch.testing.assert_close(layer.weight.grad.double(), other.weight.grad,
                                       atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
