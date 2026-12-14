"""Synthetic chord-scale panel checks. Run with python -m unittest zero423.followup.test_panel."""
import unittest

import torch

if __package__:
    from . import panel
else:
    import panel


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


def airfoils():
    """Symmetric section at zero and positive incidence, then a cambered section."""
    x = torch.zeros(3, 240, 9, dtype=torch.float64)
    s = ((torch.arange(120, dtype=x.dtype)+.5)/120).repeat(2)
    side = torch.ones_like(s)
    side[120:] = -1
    thickness = .6*(.2969*s.sqrt()-.126*s-.3516*s**2+.2843*s**3-.1036*s**4)
    camber = x.new_tensor([0., 0., .03])[:, None]
    height = 4*camber*s*(1-s) + side*thickness
    x[..., 0], x[..., 1] = (s+3)/8, (height+2)/4
    x[..., 2] = 1
    x[..., 3:5] = x.new_tensor([[60., 0.], [60., 4.], [58., 2.]])[:, None]
    slope = torch.gradient(height.reshape(3, 2, 120), spacing=1./120, dim=2)[0].flatten(1)
    x[..., 5] = -slope*side
    x[..., 6] = side
    x[..., 5:7] /= x[..., 5:7].norm(dim=-1, keepdim=True)
    x[:, 7::15, 7] = 1
    x[:, 7::15, 8] = x.new_tensor([0., 200., 100.])[:, None]*side[7::15]
    return x


class TestPanel(unittest.TestCase):
    def setUp(self):
        self.x = airfoils()
        self.solution = panel.solve(self.x)

    def test_structure_and_side_order(self):
        (start, t, length), z, speed, flow, gamma = self.solution
        self.assertEqual(start.shape, (3, 80, 2))
        self.assertEqual(z.shape, (3, 80, 2))
        self.assertEqual(gamma.shape, (3, 3))
        self.assertTrue((length > 0).all())
        torch.testing.assert_close(t.norm(dim=-1), torch.ones_like(length))
        torch.testing.assert_close(start+length[..., None]*t, start.roll(-1, 1))
        self.assertTrue(((start*panel._rot(t)*length[..., None]).sum((1, 2)) < 0).all())
        torch.testing.assert_close(speed*flow, self.x[:, :1, 3:5])
        torch.testing.assert_close(panel.solve(self.x.roll(120, 1)), self.solution)
        self.assertLess(float(gamma[0].abs().max()), 1.e-10)
        self.assertGreater(float(gamma[1:, 0].abs().min()), .01)
        self.assertGreater(float((gamma[1:, 1]-gamma[1:, 0]).abs().min()), .01)
        self.assertLessEqual(float((gamma[:, 1:]-gamma[:, :1]).abs().max()), .2+1.e-12)
        bad = self.x.clone()
        bad[0, 5] = bad[0, 2]
        # Repeated nearest-surface samples are resampled by arclength.
        self.assertTrue((panel.panels(bad)[2] > 0).all())
        self.assertTrue(torch.isfinite(panel.solve(bad)[-1]).all())
        bad[0, :, :2] = 0
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            panel.panels(bad)

    def test_duplicate_does_not_resample_other_cases(self):
        batch = self.x.clone()
        batch[0, 5] = batch[0, 2]
        batch[1, 128] = batch[1, 125]
        mixed = panel.panels(batch)
        for i in range(len(batch)):
            individual = panel.panels(batch[i:i+1])
            torch.testing.assert_close(tuple(field[i:i+1] for field in mixed), individual,
                                       rtol=0., atol=0.)

    def test_boundary(self):
        p, z, _, flow, gamma = self.solution
        start, t, length = p
        center = start + .5*length[..., None]*t
        normal = -panel._rot(t)
        a, d = panel._combine(z, *panel._influence(p, center, boundary=True), flow)
        u = a[:, None]+gamma[:, :, None, None]*d[:, None]
        # Every circulation leaves normal velocity zero. Only the uncorrected
        # prior chooses the circulation by enforcing the trailing-edge condition.
        self.assertLess(float(panel._dot(u, normal[:, None]).abs().max()), 1.e-10)
        kutta = panel._dot(u[:, 0], t)[:, [0, -1]].sum(1)
        self.assertLess(float(kutta.abs().max()), 1.e-9)
        q = (center + 1.e-8*normal)/start.new_tensor([8., 4.])
        actual = panel.predict(self.solution, q)
        torch.testing.assert_close(actual[..., :2]/self.solution[2][:, None], u,
                                   atol=5.e-6, rtol=0.)

    def test_no_readings_and_pressure_gauge(self):
        x = self.x.clone()
        x[:, 7::15, 8] += x.new_tensor([1.e5, -500., 3.e4])[:, None]
        torch.testing.assert_close(panel.solve(x), self.solution, atol=1.e-11, rtol=0.)
        x[..., 7] = 0
        missing = panel.solve(x)
        torch.testing.assert_close(missing[-1], self.solution[-1][:, :1].expand(-1, 3),
                                   atol=0, rtol=0)
        x[..., 8] = 0
        torch.testing.assert_close(panel.solve(x), missing, atol=0, rtol=0)

    def test_masked_payload_never_used(self):
        x = self.x.clone()
        x[:, 7, 7:9] = 0
        reference = panel.solve(x)
        x[:, 7, 8] = 1.e5
        torch.testing.assert_close(panel.solve(x), reference, atol=0, rtol=0)
        # A single active tap has no identifiable pressure contrast.
        x[..., 7] = 0
        x[:, 7, 7] = 1
        gamma = panel.solve(x)[-1]
        torch.testing.assert_close(gamma, gamma[:, :1].expand_as(gamma), atol=0, rtol=0)

    def test_physical_inflow(self):
        x = self.x.clone()
        x[..., 3:5] *= 2.
        x[..., 8] *= 4.
        q = x.new_tensor([[.47, .56], [.45, .46]]).expand(3, -1, -1)
        out = panel.predict(self.solution, q)
        scaled = panel.predict(panel.solve(x), q)
        torch.testing.assert_close(scaled, out*x.new_tensor([2., 2., 4.]))
        x[1, :, 3:5] = 0
        with self.assertRaisesRegex(ValueError, 'inflow'):
            panel.solve(x)

    def test_near_far_and_bernoulli(self):
        speed = self.solution[2][:, None]
        far = self.x.new_tensor([[500., 100.], [300., 300.]]).expand(3, -1, -1)
        out = panel.predict(self.solution, far)
        self.assertEqual(tuple(out.shape), (3, 3, 2, 3))
        torch.testing.assert_close(out[..., :2], self.x[:, None, :1, 3:5].expand_as(out[..., :2]),
                                   atol=.002, rtol=0.)
        self.assertLess(float(out[..., 2].abs().max()), .05)
        # Include singular polygon corners and points just above/below the body.
        near = self.solution[0][0]/self.x.new_tensor([8., 4.])
        q = torch.cat((near, self.x.new_tensor([[.44, .53], [.44, .47]]).expand(3, -1, -1)), 1)
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                out = panel.predict(panel.solve(self.x.to(dtype)), q.to(dtype))
                self.assertTrue(torch.isfinite(out).all())
                u2 = out[..., :2].square().sum(-1, keepdim=True)
                self.assertTrue((u2.sqrt() <= 3.00001*speed).all())
                torch.testing.assert_close(u2 + 2*out[..., 2:], speed.to(dtype).square().expand_as(u2),
                                           rtol=3.e-6, atol=1.e-8)


if __name__ == '__main__':
    unittest.main()
