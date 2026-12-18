"""Checks on the new paired experiment, ablations and the posterior initializer."""
import unittest
import numpy as np
import torch
from evolve import panel
from . import posterior, physics, synthetic, score


class ProtocolTests(unittest.TestCase):
    def test_paired_examples(self):
        a, b = synthetic.generate(n=1)
        self.assertEqual(a.shape, (72, 5, 15))
        self.assertEqual(b.shape, (72, 2, 2, 100))
        self.assertTrue(np.all(np.linalg.norm((b[:, 0]-b[:, 1]).reshape(72, -1), axis=1)>0))
        np.testing.assert_allclose(np.mean(a[:, -1], 1), 0., atol=3.e-7)
        np.testing.assert_allclose(np.mean(a*a, (1, 2)), 1., atol=3.e-7)

    def test_prior_and_gradients(self):
        q = np.random.default_rng(0).normal(size=(4, 5, 20, 20)).astype("f4")
        q[:, :, ~panel.MASK] = 0
        ref = physics.predict(q)["Physics"]
        x = torch.from_numpy(q)
        y = torch.ones((4, 2, 100))
        model = posterior.build("Posterior", panel.MASK)
        p = model(x)
        np.testing.assert_allclose(p[0].detach().numpy(), ref, atol=2.e-6)
        for w in p[-2:]:
            torch.testing.assert_close(w.sum(1), torch.ones(4, dtype=w.dtype))
        posterior.criterion(p, y).backward()
        g = model.adjust[-1].weight.grad
        self.assertTrue(g.isfinite().all().item() and (g.abs().sum(1)>0).all().item())

    def test_control_sets(self):
        self.assertEqual(len(score.ALL), len(set(score.ALL)))
        for arm in ("NewBranch", "PlusBranch", "PostPosterior", "Physics"):
            for group in score.comparisons(arm).values():
                self.assertNotIn(arm, group)
                self.assertTrue(set(group).issubset(score.ALL))
                self.assertFalse(any(k.endswith(("Updated", "Initial")) for k in group))


if __name__=="__main__":
    unittest.main()
