"""No external data needed. Run python -m unittest intervention.test_fixed."""
import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

if __package__:
    from . import fixed
else:
    import fixed


def fixture(task):
    g = np.random.default_rng(196)
    din, dout = dict(LDC=(3, 3), HX=(5, 4), LK=(11, 1))[task]
    n = 18
    x = g.standard_normal((n, 90, din)).astype('f')
    y = g.standard_normal((n, 3 if task == 'LK' else 12, dout)).astype('f')
    stations = None
    groups = np.arange(n)
    if task == 'LK':
        stations = np.arange(n)//3
        groups = stations//2
        q = np.full((n, 3, 2), .5, dtype='f')
        q[:, :, 1] = [.1, .2, .3]
        q[1::3, :, 1] = [.3, .4, .5]
        q[2::3, :, 1] = [.4, .5, .6]
        q[-1, :, 1] = [.7, .8, .9]
        # A repeated station number in a different lake is not a match.
        stations[-1] = stations[0]
        x[..., 8] += 40.
        x[..., 2] += 15.
    else:
        theta = np.arange(12)*np.pi/6
        r = np.linspace(.28, .48, 12)
        q = .5+np.stack((r*np.cos(theta), r*np.sin(theta)), -1).astype('f')
    return SimpleNamespace(name='train', task=task, n=n, x=x, y=y, q=q, mask=None,
                           stations=stations, groups=groups, xm=np.zeros(din), xs=np.ones(din),
                           ym=y.mean((0, 1)), ys=y.std((0, 1)), observations=lambda i:x[i])


class FixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def test_shared_initialization_and_exact_loss(self):
        for task in ('HX', 'LK', 'LDC'):
            with self.subTest(task=task):
                t = fixture(task)
                sample = fixed.sampler(t)
                self.assertFalse(json.loads(json.dumps(sample.info))['causal'])
                batch = sample.batch(np.random.default_rng(70), 8, 'cpu')
                x, q, ctx, y = batch
                torch.manual_seed(4)
                direct = fixed.build(t, 16, False)
                torch.manual_seed(4)
                paired = fixed.build(t, 16, True)
                for k, v in direct.state_dict().items():
                    self.assertTrue(torch.equal(v, paired.state_dict()[k]))
                pred = direct(x, q)
                self.assertTrue(torch.equal(pred, paired(x, q)))
                self.assertTrue(torch.equal(pred, direct.train_prediction(x, q)))
                e = pred-y
                if task == 'LK':
                    diff = e[::2, :, None, 0]-e[1::2, None, :, 0]
                else:
                    diff = e[::2]-e[1::2]
                change = diff[ctx.expand_as(diff).bool()].square().mean()/2
                absolute = e.square().mean()
                for net, value in ((direct, absolute), (paired, absolute+change)):
                    loss = net.loss(*batch)
                    torch.testing.assert_close(loss*net.loss_scale, value)
                    loss.backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                self.assertGreater(float(change.detach()), 0.)
                fake = torch.rand(8, 13, 2)*.4+.3
                torch.testing.assert_close(paired(x, fake), torch.cat(
                    (paired(x, fake[:, :6]), paired(x, fake[:, 6:])), 1))

    def test_lake_matching_only_same_group_station_and_depth(self):
        t = fixture('LK')
        sample = fixed.sampler(t)
        self.assertFalse(sample.valid[-1])
        self.assertTrue(sample.valid[:-1].all())
        for i in np.flatnonzero(sample.valid):
            for j in sample.pool[i]:
                self.assertNotEqual(i, j)
                self.assertEqual((t.groups[i], t.stations[i]), (t.groups[j], t.stations[j]))
                self.assertTrue(set(t.q[i, :, 1]) & set(t.q[j, :, 1]))
        _, q, ctx, _ = sample.batch(np.random.default_rng(1), 128, 'cpu')
        common = (q[::2, :, None] == q[1::2, None]).all(-1)
        self.assertTrue((~ctx.bool() | common).all())

    def test_no_change_falls_back_to_absolute_loss(self):
        for task in ('LK', 'LDC', 'HX'):
            t = fixture(task)
            t.x[:] = t.x[0]
            sample = fixed.sampler(t)
            self.assertFalse(sample.valid.any())
            batch = sample.batch(np.random.default_rng(4), 8, 'cpu')
            self.assertEqual(float(batch[2].sum()), 0.)
            paired = fixed.build(t, 8, True)
            self.assertTrue(torch.isfinite(paired.loss(*batch)))

    def test_deterministic_input_only_matches(self):
        for task in ('LK', 'LDC', 'HX'):
            t = fixture(task)
            a = fixed.sampler(t)
            t.y = -t.y
            b = fixed.sampler(t)
            np.testing.assert_array_equal(a.pool, b.pool)
            np.testing.assert_array_equal(a.valid, b.valid)
            for x, y in zip(a.batch(np.random.default_rng(9), 8, 'cpu')[:3],
                            b.batch(np.random.default_rng(9), 8, 'cpu')[:3]):
                self.assertTrue(torch.equal(x, y))
            with self.assertRaises(ValueError):
                b.batch(np.random.default_rng(9), 7, 'cpu')

    def test_train_only(self):
        for task in ('LDC', 'LK', 'HX'):
            t = fixture(task)
            t.name = 'test'
            with self.assertRaises(ValueError):
                fixed.sampler(t)
            with self.assertRaises(ValueError):
                fixed.build(t, 12, True)
            with self.assertRaises(ValueError):
                fixed.audit_validation(t)

    def test_validation_audit_needs_no_labels(self):
        for task in ('LDC', 'HX', 'LK'):
            t = fixture(task)
            t.name = 'val'
            del t.y
            info = fixed.audit_validation(t)
            self.assertGreater(info['edges'], 0)
            self.assertEqual(info['eligible'], t.n - int(task == 'LK'))
            if task == 'LK':
                self.assertGreaterEqual(info['common_depths'], info['edges'])
            else:
                self.assertEqual(info['common_probes'], len(t.q))
            json.dumps(info, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
