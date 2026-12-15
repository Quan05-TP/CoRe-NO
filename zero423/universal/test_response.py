"""Synthetic checks of group exclusion, blinding and frozen state."""
import copy
import unittest

import numpy as np
import torch

from .model import Anchor
from .response import Correction, _folds
from .test_model import _view


def make(task='CH'):
    v = _view(task)
    v.groups = np.arange(len(v.x))//2
    anchor = Anchor(v, width=24, response=False)
    return v, Correction(v, anchor, width=24)


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_group_oof(self):
        groups = np.arange(9)//2
        programs = np.arange(9)[:, None]
        programs[2] = programs[0]
        folds = _folds(groups, programs)
        self.assertEqual(len(set(folds[:4])), 1)
        v, net = make()
        x = torch.from_numpy(v.x.copy())
        self.assertEqual(len(net.folds.unique()), 5)
        ids = np.flatnonzero(v.groups == v.groups[0])
        self.assertEqual(len(set(net.folds[ids].tolist())), 1)
        order = torch.randperm(len(x))
        torch.testing.assert_close(net.expected(x[order]), net.held[order])
        # Perturb all readings for that group. Its own OOF predictor must
        # remain unchanged. Other fold predictors and the ensemble must move.
        v.x[ids, :, -1] += 14.
        changed = Correction(v, copy.deepcopy(net.anchor), width=24)
        torch.testing.assert_close(net.expected(x[ids]), changed.expected(x[ids]))
        self.assertFalse(torch.equal(net.held, changed.held))
        net.eval()
        changed.eval()
        self.assertFalse(torch.equal(net.expected(x), changed.expected(x)))
        with torch.no_grad():
            y = net.expected(x)
            net.held.fill_(float('nan'))
            torch.testing.assert_close(y, net.expected(x))

    def test_response_linearity_and_shift(self):
        for t in ('AR', 'AA', 'AG', 'CH'):
            with self.subTest(task=t):
                v, net = make(t)
                net.eval()
                x = torch.from_numpy(v.x[:3].copy())
                q = torch.rand(3, 27, 2)
                pred = net.expected(x)
                clean = x.clone()
                clean[:, net.ids, -1] = pred
                base, zero = net.parts(clean, q)
                self.assertEqual(int(zero.count_nonzero()), 0)
                torch.testing.assert_close(net.anchor(x, q), base, rtol=0, atol=0)
                a = x.clone()
                a[..., -1] = .5*(x[..., -1]+clean[..., -1])
                delta = net.parts(x, q)[1]
                self.assertGreater(float(delta.abs().sum()), 0)
                torch.testing.assert_close(net.parts(a, q)[1]*2, delta)
                net.shifted = True
                y = (x[:, net.ids, -1]-pred)/net.rms
                y = y.view(len(x), -1, 8).roll(4, 2).flatten(1)
                torch.testing.assert_close(net.innovations(x), (y@net.modes)*net.gain)
                torch.testing.assert_close(net(clean, q), base, rtol=0, atol=0)
                self.assertFalse(torch.equal(delta, net.parts(x, q)[1]))

    def test_optimizer_and_checkpoint(self):
        v, net = make('AG')
        x = torch.from_numpy(v.x.copy())
        q = torch.rand(len(x), 24, 2)
        old = copy.deepcopy(net.anchor.state_dict())
        net.train()
        self.assertFalse(net.anchor.training)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        net(x, q, None).square().mean().backward()
        self.assertTrue(all(p.grad is None for p in net.anchor.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in net.parameters() if p.requires_grad))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        torch.testing.assert_close(old, net.anchor.state_dict(), atol=0, rtol=0)
        _, other = make('AG')
        other.load_state_dict(net.state_dict())
        net.eval()
        other.eval()
        torch.testing.assert_close(other(x, q), net(x, q))

    def test_reject_invalid_views(self):
        v, net = make()
        with self.assertRaises(ValueError):
            Correction(v, Anchor(v, response=True))
        v.name = 'val'
        with self.assertRaises(ValueError):
            Correction(v, net.anchor)
        v = _view('LK', True)
        with self.assertRaises(ValueError):
            Correction(v, Anchor(v, response=False))


if __name__ == '__main__':
    unittest.main()
