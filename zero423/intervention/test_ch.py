import unittest
from types import SimpleNamespace

import numpy as np
import torch

from . import ch


def synthetic():
    rng = np.random.default_rng(18)
    raw = np.zeros((6, 128, 10), np.float32)
    raw[..., 0] = np.tile((np.arange(8)+.5)/8, 16)
    raw[..., 1] = np.tile(np.repeat((0, 1), 8), 8)
    raw[..., 2] = np.repeat(np.arange(8)/8, 16)
    raw[..., 3] = np.repeat([6., 6.47712, 7.], 2)[:, None]
    raw[..., 4:8] = 1.
    raw[2:4, :, 4:8] = [.5, 2., 2., .75]
    raw[..., 8] = rng.random((6, 128))*.1
    raw[..., 9] = .85-.7*raw[..., 1]+rng.normal(0, .0003, (6, 128))
    raw[1::2, :16, 9] = raw[::2, :16, 9]
    q = np.column_stack(((np.arange(8)*8+4.5)/64,
                         (np.array([2,5,8,11,20,23,26,29])+.5)/32)).astype('f')
    y = rng.random((3, len(q), 1)).repeat(2, 0).astype('f')
    y[1::2] += .00015
    ix = np.array([5,0,3,2,1,4])
    tr = SimpleNamespace(task='CH', name='train', x=raw[ix], q=q, y=y[ix],
                         xm=np.zeros(10, 'f'), xs=np.ones(10, 'f'),
                         ym=np.array([.5], 'f'), ys=np.array([.2], 'f'),
                         groups=np.array(['x','x','y','y','z','z'])[ix])
    tr.observations = lambda ids: (tr.x[ids]-tr.xm)/tr.xs
    return tr


class ThermalTest(unittest.TestCase):
    def setUp(self):
        self.tr = synthetic()
        self.s = ch.sampler(self.tr)
        self.x, self.q, _, self.y = self.s.batch(np.random.default_rng(123), 8, 'cpu')
        # Include near-wall queries in the symmetry and deployment checks.
        self.q = self.q.clone()
        self.q[:, 0, 1] = .5/32
        self.q[:, -1, 1] = 1.-.5/32
        torch.manual_seed(901)
        self.net = ch.build(self.tr, 16, True)
        # Test the symmetry after a nontrivial state-dependent fit.
        nn = self.net.decode[-1]
        torch.nn.init.normal_(nn.weight, std=.2)

    def test_pair_assembly_and_invalid_pairs(self):
        self.assertEqual(self.s.info['families'], 3)
        self.assertTrue(torch.equal(self.x[::2, :16, 9], self.x[1::2, :16, 9]))
        self.assertFalse(torch.equal(self.x[::2, :, 8], self.x[1::2, :, 8]))
        with self.assertRaises(ValueError):
            self.s.batch(np.random.default_rng(123), 3, 'cpu')
        tr = synthetic()
        tr.name = 'val'
        with self.assertRaises(ValueError):
            ch.build(tr, 16, False)
        tr = synthetic()
        tr.x[1, 3, 9] += 1.e-2
        with self.assertRaises(ValueError):
            ch.sampler(tr)

    def test_matched_training_and_gradients(self):
        torch.manual_seed(13)
        direct = ch.build(self.tr, 16, False)
        torch.manual_seed(13)
        paired = ch.build(self.tr, 16, True)
        for k, v in paired.state_dict().items():
            self.assertTrue(torch.equal(v, direct.state_dict()[k]))
        x, q, ctx, y = self.s.batch(np.random.default_rng(31), 8, 'cpu')
        d = direct.loss(x, q, ctx, y)
        p = paired.loss(x, q, ctx, y)
        torch.testing.assert_close(d, (direct(x, q)-y).square().mean())
        self.assertGreater(p.item(), d.item())
        p.backward()
        self.assertTrue(all(torch.isfinite(a.grad).all() for a in paired.parameters()))
        self.assertGreater(paired.decode[-1].weight.grad[1].abs().sum().item(), 0.)

    def test_single_program_and_pre_command_only(self):
        x, q = self.x, self.q
        y = self.net(x, q)
        altered = x.clone()
        altered[:, 16:, 9] = torch.randn_like(altered[:, 16:, 9])
        torch.testing.assert_close(self.net(altered, q), y)
        chunked = torch.cat([self.net(x[:1], part) for part in q[:1].split(3, dim=1)], dim=1)
        torch.testing.assert_close(chunked, y[:1])
        base, response = self.net.parts(x, q)
        torch.testing.assert_close(base[::2], base[1::2])
        self.assertTrue(torch.all(response >= 0))
        x0 = x.clone()
        x0[:, :, 8] = 0.
        torch.testing.assert_close(self.net(x0, q), base)

    def test_horizontal_periodicity_and_reflection(self):
        y = self.net(self.x, self.q)
        for flip in (True, False):
            x = self.x.clone()
            u = x[:, :, 8:].reshape(len(x), 16, 8, 2)
            q = self.q.clone()
            if flip:
                x[:, :, 8:] = u.flip(2).reshape(len(x), 128, 2)
                q[..., 0] = 1.-q[..., 0]
            else:
                x[:, :, 8:] = u.roll(2, 2).reshape(len(x), 128, 2)
                q[..., 0] = (q[..., 0]+.25).remainder(1.)
            torch.testing.assert_close(self.net(x, q), y, atol=2.e-5, rtol=2.e-5)

    def test_cell_averages(self):
        z = torch.tensor([.5/32, 3.5/64, 4.5/128, .5])
        torch.testing.assert_close(ch.Thermal._offset(z)*2*3.**.5,
                                   torch.tensor([1./32, 1./64, 1./128, 0.]))

    def test_physics_only_control_is_deterministic_and_linear(self):
        x, q = self.x, self.q
        a = ch.build(self.tr, 16, False)
        b = ch.build(self.tr, 16, True)
        # Random hidden layers cannot contribute before a training step.
        torch.testing.assert_close(a(x, q), b(x, q))
        x0 = x.clone()
        x0[:, :, 8] = 0.
        plate = .125/x[:, None, 0, 4:6]
        analytic = 1.-(q[..., 1:]+plate[..., :1])/(1.+plate.sum(-1, keepdim=True))
        torch.testing.assert_close(a(x0, q)*a.ys+a.ym, analytic)
        torch.testing.assert_close(a((x+x0)/2, q), (a(x, q)+a(x0, q))/2)


if __name__ == '__main__':
    unittest.main()
