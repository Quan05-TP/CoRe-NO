"""Synthetic CPU checks for staged publication, preemption and the global test gate."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from engine import load
from other_data import publish, save_split
import rolling
import run


class RollingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name) / 'data'
        self.out = Path(temp.name) / 'out'

    def make(self, task):
        def fixture(folder):
            rng = np.random.default_rng(25)
            splits = {}
            for split, n in [('train', 12), ('val', 3), ('test', 3)]:
                k = 5 if split == 'test' else run.BUDGET[task]
                splits[split] = save_split(folder, split, rng.random((n, 8, 3)),
                    rng.random((k, 2)), rng.random((n, k, 1)), [split + str(i) for i in range(n)])
            return dict(splits=splits, diagnostic=True)
        publish(self.data, task, fixture)

    def args(self, action='all', *more):
        cmd = ['rolling.py', action, '--data', str(self.data), '--out', str(self.out),
               '--devices', 'cpu', '--cpu-workers', '2', '--demo', '--tasks', 'LDC', 'HX',
               '--methods', 'P', '--seeds', '13', '29', '47', '--batch', '2', '--support', '2',
               '--steps', '1', '--validate', '1', '--width', '16', '--queries', '4',
               '--support-points', '4', '--poll-seconds', '.05', '--idle-minutes', '.005', *more]
        with patch.object(sys, 'argv', cmd):
            return rolling.parse()

    def test_dispatch_order(self):
        rows = run.design()
        self.assertEqual(len(rows), 423)
        self.assertEqual(rolling.needs(dict(task='XC')), {'RP', 'RW', 'RN', 'RD'})
        busy = {'LDC-P-13', 'LDC-MIMO-13'}
        choose = lambda ready, done: rolling.next_row(rows, False, ready, done, busy, {}, False)
        self.assertEqual(choose({'LDC', 'HX'}, set())['order'], 'dev')
        only = [r for r in rows if r['task'] == 'LDC' and r['method'] == 'P']
        self.assertIsNone(rolling.next_row(only, False, {'LDC'}, set(), busy, {}, False))
        later = rolling.next_row(only, False, {'LDC'}, {'LDC-P-13'}, {'LDC-P-29'}, {}, False)
        self.assertEqual(later['seed'], 47)
        self.assertEqual(rolling.next_row(rows, True, {'LK'}, set(), set(), {}, False)['method'], 'XGB')

    def test_production_guard(self):
        a, opts = self.args()
        a.demo = False
        with self.assertRaisesRegex(ValueError, '423'):
            rolling.execute(a, opts)
        with self.assertRaisesRegex(ValueError, 'freeze'):
            rolling.execute(*self.args('score'))

    def test_incremental(self):
        self.make('LDC')
        self.assertEqual(rolling.execute(*self.args()), 75)
        self.assertEqual(load(self.out / 'rolling.json')['fits'], 3)
        self.assertFalse((self.out / 'freeze.json').exists())
        self.assertFalse(list(self.out.glob('*/scores.json')))
        old = (self.out / 'LDC-P-13/fit.json').stat().st_mtime_ns
        first = load(self.out / 'manifest.json')['data']
        self.assertEqual(set(first), {'LDC'})
        with self.assertRaisesRegex(ValueError, 'changed code'):
            rolling.execute(*self.args('all', '--lr', '0.003'))
        self.make('HX')
        self.assertEqual(rolling.execute(*self.args('train')), 0)
        self.assertEqual(old, (self.out / 'LDC-P-13/fit.json').stat().st_mtime_ns)
        self.assertEqual(len(load(self.out / 'freeze.json')['models']), 6)
        self.assertFalse(list(self.out.glob('*/scores.json')))
        self.assertEqual(rolling.execute(*self.args('all')), 0)
        with (self.out / 'metrics.csv').open() as fp:
            self.assertEqual(len(list(csv.DictReader(fp))), 6)
        self.assertEqual(len(load(self.out / 'pilot.json')), 2)
        self.assertEqual(load(self.out / 'rolling.json')['state'], 'complete')
        with (self.data / 'LDC/train.npz').open('ab') as f:
            f.write(b'damaged')
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            rolling.execute(*self.args('score'))


if __name__ == '__main__':
    unittest.main()
