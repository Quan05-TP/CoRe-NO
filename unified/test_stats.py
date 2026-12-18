"""Synthetic score-receipt tests. No datasets or trained models."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from . import stats


class Comparison(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.tasks = ['A','B']
        self.arms = ['Control','Shared','Kernel']
        self.seeds = [13,29,47]
        for i,t in enumerate(self.tasks):
            groups = [f'g{j}' for j in range(4+7*i)]
            for a in self.arms:
                for s in self.seeds:
                    scale = dict(Shared=1.,Control=2. if t=='A' else .5,Kernel=3.)[a]
                    values = scale*(np.arange(len(groups))+s)
                    r = dict(task=t,arm=a,seed=s,errors=values.tolist(),groups=groups,
                             panel=t*64,budget=30.,seconds=30.25 if s==47 and a=='Shared' else 10.,
                             steps=0 if a=='Kernel' else 500,params=0 if a=='Kernel' else 21,
                             inference=.1,distinct=str(s))
                    (self.folder/f'{t}.{a}.{s}.json').write_bytes(stats._encode(r))
        (self.folder/'policy.json').write_text('{}')

    def edit(self,name,**updates):
        path = self.folder/(name+'.json')
        r = json.loads(path.read_bytes())
        path.write_bytes(stats._encode(dict(r,**updates)))

    def run_report(self,dest='out',**kwargs):
        return stats.report(self.folder,self.folder/dest,self.tasks,self.arms,
                            kwargs.pop('seeds',self.seeds),draws=240,**kwargs)

    def test_equal_task_means_and_receipt_costs(self):
        tables = self.run_report()
        rows = [r for r in tables['ratios'] if r['comparison']==stats.BEST]
        for r in rows:
            expected = 1.25 if r['metric']=='arithmetic' else 1.
            for k in ('ratio','lo95','hi95','sim_lo95','sim_hi95','ratio_13','ratio_29','ratio_47'):
                self.assertAlmostEqual(r[k],expected)
            self.assertEqual(r['wins'],1)
        for r in tables['contrasts']:
            if r['comparison']==stats.BEST:
                self.assertEqual(r['control'],'Control')
                self.assertEqual(r['seed_wins'],3 if r['task']=='A' else 0)
                self.assertEqual(r['object_wins'],4 if r['task']=='A' else 0)
        out = self.folder/'out'
        stamp = json.loads((out/'audit.json').read_bytes())
        self.assertEqual(stamp['over_budget'],2)
        self.assertEqual(stamp['max_overrun_seconds'],.25)
        self.assertFalse(stamp['budget_ok'])
        self.assertEqual(stamp['receipts'],18)
        self.assertEqual(stamp['simultaneous_family'],4)
        for name,pin in stamp['output_sha256'].items():
            self.assertEqual(stats._digest((out/name).read_bytes()),pin)
        with (out/'per_seed.csv').open(encoding='utf8') as f:
            self.assertEqual(len(list(csv.DictReader(f))),18)
        with self.assertRaisesRegex(ValueError,'fresh output'):
            self.run_report()

    def test_reselection_and_simultaneous_family(self):
        for s in self.seeds:
            self.edit(f'A.Control.{s}',errors=[.2,1.8,1.8,.2])
            self.edit(f'A.Kernel.{s}',errors=[1.8,.2,.2,1.8])
            self.edit(f'A.Shared.{s}',errors=[1.]*4)
        first = self.run_report()
        self.assertEqual(first,self.run_report('repeat'))
        rows = [r for r in first['contrasts'] if r['task']=='A']
        best = rows[0]
        self.assertEqual(best['control'],'Control')
        self.assertAlmostEqual(best['ratio'],1.)
        self.assertGreaterEqual(best['lo95'],1.-1.e-12)
        self.assertGreater(best['hi95'],1.)
        for k in ('ratio','sim_lo95','sim_hi95'):
            self.assertEqual(best[k],max(r[k] for r in rows[1:]))
        other = self.run_report('control',primary='Kernel')
        self.assertEqual(other['contrasts'][0]['primary'],'Kernel')

    def test_reject_unpaired_budget_or_order(self):
        name = 'A.Shared.13'
        old = (self.folder/(name+'.json')).read_bytes()
        for update in [dict(groups=['g0','g1','g1','g3']),
                       dict(groups=['g1','g0','g2','g3']),dict(budget=45.),
                       dict(panel='other'),dict(seed=29),dict(seconds=-1.),
                       dict(errors=[1.,2.,3.]),dict(errors=[1.,2.,3.,False])]:
            self.edit(name,**update)
            with self.assertRaises(ValueError):
                self.run_report()
            (self.folder/(name+'.json')).write_bytes(old)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            self.run_report(seeds=[13,29,47,71])
        with self.assertRaisesRegex(ValueError,'foreign'):
            self.run_report(seeds=[13])
        self.assertFalse((self.folder/'out').exists())

    def test_missing_repetition_or_undefined_ratio(self):
        for s in self.seeds:
            self.edit(f'A.Control.{s}',errors=[0.]*4)
        tables = self.run_report()
        self.assertIsNone(tables['contrasts'][0]['ratio'])
        self.assertIsNone(tables['ratios'][0]['ratio'])
        self.assertIsNone(tables['ratios'][0]['sim_lo95'])
        self.assertIn('n/a',(self.folder/'out'/'summary.md').read_text(encoding='utf8'))
        for t in self.tasks:
            for a in self.arms:
                for s in self.seeds[1:]:
                    (self.folder/f'{t}.{a}.{s}.json').unlink()
        rows = self.run_report('single',seeds=[13])['contrasts']
        self.assertTrue(all(r['lo95'] is None and r['sim_hi95'] is None for r in rows))
