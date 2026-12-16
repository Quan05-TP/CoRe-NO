"""Regression tests for masked acquisition and Gaussian likelihood gradients."""
import math
import unittest

import torch

from .baseline_operators import _nll
from .baseline_tests import _batch
from .baselines import build


class Stability(unittest.TestCase):
    def setUp(self):
        n = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, n)
        torch.set_num_threads(1)
        torch.manual_seed(101)

    def test_masked_sensor_backward(self):
        # Darcy, Transport and AirfRANS use one real channel out of 32.
        for n in (1, 3, 32):
            b = _batch(32, 32)
            b["tm"][:, n:] = False
            b["cm"][:, 2:] = False
            b["acquisition"] = True
            b["sy"][:, :, n:] = float("nan")
            model = build("GlobalGaussian", "Darcy")
            out = model(b)
            loss = out["gain"].sum() + out["aux"] + out["nll"](torch.randn_like(out["mean"]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                if p.grad is not None))

    def test_dense_reference(self):
        b = _batch()
        b["cm"][:, -1] = False
        b["w"][:, -2:] = 0
        valid = b["cm"][:, None] & (b["w"][..., None] > 0)
        y = torch.randn(2, 7, 4, dtype=torch.double)
        mu = torch.randn_like(y, requires_grad=True)
        diag = (torch.rand_like(y)+.001).requires_grad_()
        for rank in (0, 4):
            a = torch.randn(2, 28, rank, dtype=torch.double, requires_grad=True)
            actual = _nll(b, mu, diag, a if rank else None)(y)
            terms = []
            for i in range(2):
                mask = valid[i]
                r = (y[i]-mu[i])[mask]
                f = a[i][mask.flatten()]
                cov = torch.diag(diag[i][mask]) + f @ f.mT
                terms.append(.5*((r @ torch.linalg.solve(cov, r) +
                                  torch.logdet(cov))/len(r) + math.log(2*math.pi)))
            expected = torch.stack(terms).mean()
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
            params = (mu, diag, a) if rank else (mu, diag)
            torch.testing.assert_close(torch.autograd.grad(actual, params),
                                       torch.autograd.grad(expected, params),
                                       atol=1e-9, rtol=1e-8)

    def test_large_finite_diagonal_residual(self):
        b = _batch()
        mean = torch.full((2, 7, 4), 1e19, requires_grad=True)
        score = _nll(b, mean, torch.full_like(mean, 1e-4))(torch.zeros_like(mean))
        self.assertTrue(torch.isfinite(score))
        self.assertTrue(torch.isfinite(torch.autograd.grad(score, mean)[0]).all())


if __name__ == "__main__":
    unittest.main()
