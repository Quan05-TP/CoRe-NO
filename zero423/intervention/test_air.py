"""Synthetic checks of information boundaries and the matched training graph."""
from types import SimpleNamespace
import unittest
import torch
import numpy as np
from . import air
try:
    from ..followup.test_panel import airfoils
except ImportError:
    from followup.test_panel import airfoils


def training():
    x = airfoils().float().numpy()
    x = x[[0, 1, 2, 1]].copy()
    x[3, :, 3] += 15
    x[3, 7::15, 8] *= 2
    x[2, :, 1] += .02*np.sin(np.linspace(0, np.pi*2, 240))
    q = np.array([[.2, .4], [.7, .48], [.60, .52], [.75, .52]], dtype='f')
    q = np.broadcast_to(q[None], (len(x), len(q), 2)).copy()
    q[1, -1, 0] += .04
    y = np.random.default_rng(1).random((len(x), q.shape[1], 4), dtype='f')
    y[..., 3] *= .003
    xm, xs = np.zeros(9, dtype='f'), np.ones(9, dtype='f')
    xm[[3, 4, 8]], xs[[3, 4, 8]] = [50., 2., -22.], [14., 6., 150.]
    groups = np.array(['airFoil2D_SST_60_0_0_0_12', 'airFoil2D_SST_60_4_0_0_12',
                       'airFoil2D_SST_58_2_3_0_12', 'airFoil2D_SST_75_4_0_0_12'])
    def observations(i):
        a = (x[i]-xm)/xs
        a[..., 8] *= a[..., 7]
        return a
    return SimpleNamespace(task='AA', name='train', n=len(x), mask=None,
                           x=x, q=q, y=y, xm=xm, xs=xs, ym=y.mean((0, 1)),
                           ys=y.std((0, 1)), groups=groups, observations=observations)


class TestAir(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.tr = training()

    def test_match(self):
        tr = self.tr
        keep, neighbor, conf, info = air._match(tr)
        self.assertEqual(info['equal_nominal_geometry_pairs_unordered'], 3)
        self.assertEqual(info['anchors_with_contrast'], 3)
        self.assertEqual(info['eligible_edges_directed'], 6)
        self.assertEqual(info['aligned_nominal_equal_directed_points'], 20)
        self.assertEqual(info['contrast_points_directed'], 20)
        np.testing.assert_array_equal(keep, [2, 2, 1, 2])
        self.assertTrue(np.all(conf[4] == 0))
        self.assertTrue(np.all(conf[:2, 0] > .99))
        self.assertTrue(np.any(conf[:2, -1] == 0))
        # Selection cannot use the values of the source labels.
        tr.y.fill(123.)
        self.assertEqual(info, air.sampler(tr).info)
        tr.name = 'test'
        with self.assertRaises(ValueError):
            air.sampler(tr)
        with self.assertRaises(ValueError):
            air.build(tr, 16, True)

    def test_alignment_gate(self):
        tr = self.tr
        tr.x[:, :, 3:5] = tr.x[0, :, 3:5]
        s = air.sampler(tr)
        self.assertEqual(s.info['contrast_points_directed'], 0)
        with self.assertRaises(ValueError):
            s.batch(np.random.default_rng(1), 3, 'cpu')
        for paired in (True, False):
            net = air.build(tr, 16, paired)
            b = s.batch(np.random.default_rng(13), 4, 'cpu')
            self.assertEqual(float(b[2]['confidence'].sum()), 0.)
            self.assertTrue(torch.isfinite(net.loss(*b)))

    def test_same_budget(self):
        tr = self.tr
        cpu = torch.device('cpu')
        batches = [air.sampler(tr).batch(np.random.default_rng(97), 8, cpu) for _ in range(2)]
        torch.testing.assert_close(*batches)
        nets = []
        losses = []
        for paired, (x, q, ctx, y) in zip((False, True), batches):
            torch.manual_seed(29)
            net = air.build(tr, 32, paired)
            p = net(x, q)
            self.assertEqual(p.shape, y.shape)
            self.assertFalse(p[..., :3].count_nonzero().item())
            self.assertGreater(float(p[..., 3].detach().min()+net.origin), 0.)
            torch.testing.assert_close(p[..., 3], net.plume(ctx['static']))
            loss = net.loss(x, q, ctx, y)
            loss.backward()
            self.assertTrue(all(torch.isfinite(par.grad).all() for par in net.parameters()))
            losses.append(loss.item())
            nets.append(net)
        torch.testing.assert_close(nets[0].state_dict(), nets[1].state_dict())
        self.assertGreater(losses[1], losses[0])
        self.assertFalse(torch.equal(nets[0].head[0].weight.grad, nets[1].head[0].weight.grad))

    def test_gauge_side_order_and_chunks(self):
        tr = self.tr
        x = torch.tensor(tr.observations(slice(None)))
        q = torch.tensor(tr.q)
        net = air.build(tr, 32, True)
        expected = net(x, q)
        torch.testing.assert_close(net(x.roll(120, 1), q), expected)
        x[:, 7::15, 8] += 5.
        torch.testing.assert_close(net(x, q), expected)
        torch.testing.assert_close(torch.cat([net(x, q[:, :2]), net(x, q[:, 2:])], 1), expected)
        # The first case has both zero incidence and zero lift. A physically
        # symmetric input has no preferred orientation. Skip this tie here.
        x[..., 1] = 1.-x[..., 1]
        x[..., 4] = -x[..., 4]-2*tr.xm[4]/tr.xs[4]
        q[..., 1] = 1.-q[..., 1]
        torch.testing.assert_close(net(x, q)[1:], expected[1:], atol=5.e-5, rtol=1.e-5)

    def test_zero_change_is_level_only(self):
        tr = self.tr
        s = air.sampler(tr)
        x, q, ctx, y = s.batch(np.random.default_rng(1), 8, 'cpu')
        ctx['confidence'].zero_()
        torch.manual_seed(47)
        base = air.build(tr, 16, False)
        update = air.build(tr, 16, True)
        update.load_state_dict(base.state_dict())
        torch.testing.assert_close(base.loss(x, q, ctx, y), update.loss(x, q, ctx, y))


if __name__ == '__main__':
    unittest.main()
