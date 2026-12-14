import unittest

import torch

if __package__:
    from .observable import observable_update
else:
    from observable import observable_update


class TestObservableUpdate(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(41)
        def sample(*shape):
            return torch.randn(3, 16, *shape, dtype=torch.double, generator=rng)
        self.r, self.a, self.n = sample(), sample(4), sample(2)
        self.w = sample().square()
        self.w[:, ::3] = 0.

    def test_panel_formula(self):
        j = self.a[..., 0]
        mask = (self.w > 0).double()
        def project(x):
            return mask * (x - (x*mask).sum(1, True)/mask.sum(1, True))
        expected = (project(j)*project(self.r)).sum(1)/(project(j).square().sum(1)+.5)
        actual = observable_update(self.r, j[..., None], ridge=.5, precision=mask,
                                   nuisance=torch.ones_like(j[..., None]))[:, 0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.clamp(-.2, .2), expected.clamp(-.2, .2))

    def test_weighted_joint_solve(self):
        x = torch.cat((self.a, self.n), -1)
        lhs = x.mT @ (x * self.w[..., None])
        lhs.diagonal(dim1=-2, dim2=-1)[:, :4] += .3
        rhs = x.mT @ (self.r*self.w).unsqueeze(-1)
        expected = torch.linalg.solve(lhs, rhs)[:, :4, 0]
        actual = observable_update(self.r, self.a, precision=self.w, nuisance=self.n, ridge=.3)
        torch.testing.assert_close(actual, expected)

    def test_mask_and_gauge(self):
        n = torch.cat((self.n, self.n), -1)
        opts = dict(precision=self.w, nuisance=n, ridge=.1)
        expected = observable_update(self.r, self.a, **opts)
        r = self.r + 200*self.n[..., 0] - 70*self.n[..., 1]
        r[self.w == 0] = float('nan')
        self.a[self.w == 0] = float('inf')
        n[self.w == 0] = float('nan')
        torch.testing.assert_close(observable_update(r, self.a, **opts), expected)

    def test_unidentifiable(self):
        self.w[0] = 0.
        self.w[1, 1:] = 0.
        self.w[1, 0] = 1.
        self.a[2] = self.n[2, :, :1].expand(-1, 4)
        c = observable_update(self.r, self.a, precision=self.w, nuisance=self.n, ridge=.1)
        self.assertEqual(c.count_nonzero().item(), 0)
        c = observable_update(self.r[:, :0], self.a[:, :0], ridge=.1)
        self.assertEqual(c.count_nonzero().item(), 0)

    def test_default_and_null_direction(self):
        self.a[..., -1] = 0.
        c = observable_update(self.r.requires_grad_(), self.a, ridge=.2)
        self.assertFalse(c.requires_grad)
        self.assertEqual(c[:, -1].count_nonzero().item(), 0)
        self.assertGreater(c.abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            observable_update(self.r, self.a, ridge=0.)
        with self.assertRaises(ValueError):
            observable_update(self.r, self.a, ridge=1., precision=-self.w)


if __name__ == '__main__':
    unittest.main()
