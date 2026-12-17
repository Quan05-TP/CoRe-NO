"""External-only comparator and checkpoint tests using simulated objects."""
import io
import unittest

import numpy as np
import torch

from atlas import episodes
from . import data, experts, runner


def _fixture(task):
    rng = np.random.default_rng(56)
    n, c = {'AR': (240, 4), 'CY': (24, 2), 'HX': (100, 4),
            'LDC': (90, 3), 'PO': (24, 1), 'EL': (24, 2)}[task]
    q = rng.random((12, 2), dtype=np.float32)
    rows = []
    for i in range(18):
        count = n - i % 2 if task in ('CY', 'PO', 'EL') else n
        x = rng.random((count, 8), dtype=np.float32)
        y = rng.normal(size=(len(q), c)).astype('f')
        if task == 'AR':
            t = .5 * (1 - np.cos(np.linspace(0, np.pi, 120)))
            h = np.sqrt(t) * (1 - t) * .1
            x[:, :2] = np.stack([np.r_[t, t] / 8 + .25, np.r_[h, -h] / 4 + .5], -1)
            x[:, 2:5], x[:, 7] = [1, 40, 1], 0
        if task == 'HX':
            q[:2] = [[1, .5], [.5, 1]]
            y[0, 1:] = 0
        rows.append(dict(x=x, q=q, y=y, w=np.ones(len(q), 'f'),
                         sx=np.zeros((0, 2), 'f'), sy=np.zeros((0, 1), 'f')))
    stats = episodes.scales(rows[:-2])
    return (data._packed(rows[:-2], stats, 'cpu'),
            data._packed(rows[-2:], stats, 'cpu'), rows[:-2])


class TestSpecialists(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    def test_all_replay(self):
        self.assertEqual(set(runner.SPECIAL), {a for arms in experts.EXPERTS.values() for a in arms})
        for task, arms in experts.EXPERTS.items():
            train, val, _ = _fixture(task)
            public = runner.visible(val)
            for arm in arms:
                with self.subTest(arm=arm):
                    report, model = runner.run(train, val, task, arm, seed=13, seconds=10,
                                               batch=2, matched=1, max_steps=1)
                    self.assertEqual(report['steps'], 1)
                    self.assertEqual(report['matched_errors'], report['errors'])
                    self.assertTrue(np.isfinite(report['errors']).all())
                    cache = model.cache(train)
                    self.assertNotIn('y', cache)
                    self.assertTrue(all(torch.is_tensor(z) and len(z) == len(train['x'])
                                        for z in cache.values()))
                    snap = io.BytesIO()
                    torch.save(model.state_dict(), snap)
                    snap.seek(0)
                    replay = runner.Fit(train, arm)
                    replay.load_state_dict(torch.load(snap, weights_only=True), strict=True)
                    out = runner.predict(replay, public)
                    self.assertEqual(out.shape, val['y'].shape)
                    torch.testing.assert_close(out, runner.predict(model, public))
                    hidden = dict(val, y=torch.full_like(val['y'], float('nan')))
                    torch.testing.assert_close(out, runner.predict(replay, runner.visible(hidden)))

    def test_fitted_physical_units(self):
        for task in ('HX', 'LDC', 'AR'):
            train, _, reference = _fixture(task)
            rows = experts._rows(train, task)
            for r, expected in zip(rows, reference):
                np.testing.assert_array_equal(r['x'], expected['x'])
                np.testing.assert_array_equal(r['q'], expected['q'])
                np.testing.assert_allclose(r['y'], expected['y'], rtol=2e-6, atol=2e-7)
                if task == 'HX':
                    np.testing.assert_array_equal(r['y'][0, 1:], 0.)
                    self.assertTrue(np.any(r['y'][1, 1:] != 0.))

    @torch.no_grad()
    def test_empty_pressure_is_zero_precision(self):
        train, val, _ = _fixture('AR')
        b = runner.visible(val)
        zero = dict(b, sx=b['x'][:, :1, :2], sy=torch.zeros(2, 1, 32),
                    mask=torch.zeros(2, 1, dtype=torch.bool), acquisition=False)
        physical = []
        for arm in experts.EXPERTS['AR']:
            net = experts.build(train, arm).eval()
            z = net(net.encode(b))['mean']
            torch.testing.assert_close(z, net.model(zero)['mean'])
            physical.append(z[..., :3])
        torch.testing.assert_close(*physical)

    def test_reject_private_inputs(self):
        train, val, _ = _fixture('CY')
        b = runner.visible(val)
        net = experts.build(train, 'MGN_history')
        for d in (val, dict(b, sx=torch.zeros(2, 1, 2)), dict(b, sy=torch.zeros(2, 1, 32)),
                  dict(b, ctx=torch.ones_like(b['ctx'])), dict(b, group=torch.arange(2))):
            with self.assertRaises(ValueError):
                net.encode(d)
        with self.assertRaises(ValueError):
            net(val)
        with self.assertRaises(ValueError):
            runner.run(train, val, 'CY', 'PressureGF', 13, 1)


if __name__ == '__main__':
    unittest.main()
