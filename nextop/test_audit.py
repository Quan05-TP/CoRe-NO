"""Disposable synthetic per-object receipts only."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from . import audit


def write(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True),encoding='utf8')


def sample(root,tasks=('HX','LDC'),arms=('Response','FNO','GINO','Base'),seeds=(13,29,47)):
    for i,task in enumerate(tasks):
        n = 5+3*i
        for arm in arms:
            for seed in seeds:
                scale = dict(Response=1.,FNO=2. if i==0 else .5,GINO=3.,Base=4.)[arm]
                errors = ((np.arange(n)+seed)*scale).tolist()
                neural = arm not in audit.STATIC
                r = dict(task=task,seed=seed,arm=arm,steps=400 if neural else 0,seconds=10.,
                         params=11 if neural else 0,errors=errors,
                         meta=dict(task=task,val_count=n,val_groups_sha256='b'*64),
                         matched_errors=errors if neural else None,
                         matched_steps=200,matched_seconds=5. if neural else None)
                write(root/f'{task}.{arm}.{seed}.json',r)


class AuditChecks(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        sample(self.root)

    def change(self,name,**kwargs):
        path = self.root/name
        r = json.loads(path.read_bytes())
        write(path,dict(r,**kwargs))

    def test_pairs_keep_seed_and_object_correlations(self):
        results,policy = audit.analyze(*audit.read_panel(self.root),draws=400,seed=31)
        self.assertEqual(policy['holm_family_sizes'],dict(final=6,matched=4))
        self.assertEqual(len(results['per_seed']),24)
        for row in results['contrasts']:
            self.assertAlmostEqual(row['ratio_lo95'],row['ratio'])
            self.assertAlmostEqual(row['ratio_hi95'],row['ratio'])
            self.assertGreaterEqual(row['holm_p'],row['p'])
            if row['mode']=='matched':
                self.assertNotEqual(row['control'],'Base')
            if row['task']=='LDC' and row['control']=='FNO':
                self.assertEqual(row['seed_wins'],0)
                self.assertEqual(row['object_wins'],0)
        # Unequal object counts and task difficulty must not weight the aggregate.
        for row in results['ratios']:
            self.assertAlmostEqual(row['geometric_ratio'],1.)
            self.assertAlmostEqual(row['ratio_lo95'],1.)
            self.assertAlmostEqual(row['ratio_hi95'],1.)
            self.assertEqual(row['wins'],1)
        rows = [dict(p=p) for p in (.5,.01,.03,.02)]
        self.assertEqual(audit.holm(rows),4)
        np.testing.assert_allclose([r['holm_p'] for r in rows],[.5,.04,.06,.06])

    def test_partial_prefix_excluded_without_trimming_seeds(self):
        self.change('HX.FNO.29.json',matched_errors=None,steps=199,matched_seconds=None)
        results,_ = audit.analyze(*audit.read_panel(self.root),draws=200)
        summary = next(r for r in results['summary'] if r['task']=='HX' and r['arm']=='FNO')
        self.assertEqual(summary['matched_seeds'],2)
        self.assertEqual(summary['matched'],'incomplete')
        self.assertIsNone(summary['matched_error'])
        self.assertEqual({r['mode']:r['control'] for r in results['strongest'] if r['task']=='HX'},
                         {'final':'FNO','matched':'GINO'})
        self.change('LDC.Response.13.json',matched_errors=None,steps=78,matched_seconds=None)
        results,_ = audit.analyze(*audit.read_panel(self.root),draws=200)
        row = next(r for r in results['ratios'] if r['cohort']=='all' and r['mode']=='matched')
        self.assertEqual((row['expected'],row['task_count'],row['unavailable']),(2,1,'LDC'))

    def test_custom_controls_missing_values_and_group_conflicts(self):
        records,stamp = audit.read_panel(self.root,primary='FNO',controls=['Response','Base'],
                                         seeds=[13,29],tasks=['HX'])
        tables,_ = audit.analyze(records,stamp,draws=200)
        self.assertEqual(len(tables['contrasts']),3)
        self.assertEqual(tables['contrasts'][0]['primary'],'FNO')
        with self.assertRaisesRegex(ValueError,'incomplete'):
            audit.read_panel(self.root,controls=['Missing'])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            audit.read_panel(self.root,seeds=[13,71])
        with self.assertRaisesRegex(ValueError,'split'):
            audit.read_panel(self.root,split='test')
        self.change('HX.GINO.29.json',meta=dict(task='HX',val_count=5,val_groups_sha256='c'*64))
        with self.assertRaisesRegex(ValueError,'metadata'):
            audit.read_panel(self.root,controls=['FNO'])

    def test_corrupt_errors_and_names(self):
        for bad in ([1,2,3],[-.1]*5,[float('nan')]*5,['1.']*5,[True]*5):
            self.change('HX.GINO.29.json',errors=bad)
            with self.assertRaises(ValueError):
                audit.read_panel(self.root)
        self.change('HX.GINO.29.json',errors=[1.]*5,matched_steps=100)
        with self.assertRaisesRegex(ValueError,'prefix'):
            audit.read_panel(self.root)
        self.change('HX.GINO.29.json',matched_steps=200,seed=13)
        with self.assertRaisesRegex(ValueError,'identity'):
            audit.read_panel(self.root)

    def test_single_seed_or_zero_denominator(self):
        for seed in [13,29,47]:
            self.change(f'HX.FNO.{seed}.json',errors=[0.]*5)
        options = dict(tasks=['HX'],seeds=[13],controls=['FNO'])
        tables,_ = audit.analyze(*audit.read_panel(self.root,**options),draws=100)
        final = next(r for r in tables['contrasts'] if r['mode']=='final')
        self.assertIsNone(final['ratio'])
        self.assertIsNone(final['ratio_lo95'])
        self.assertIsNone(final['p'])
        self.assertIsNone(final['holm_p'])
        matched = next(r for r in tables['contrasts'] if r['mode']=='matched')
        self.assertAlmostEqual(matched['ratio'],.5)
        self.assertIsNone(matched['diff_hi95'])

    def test_reselect_competitor_each_draw(self):
        values = np.array([[[1.]*2]*2,[[1.]*2]*2,[[.5,1.5]]*2])
        # Opponents have equal means. The second wins when column one is sampled.
        draws = np.array([[1.,1.,.5],[1.,1.,1.5]]*100)
        row,reselected = audit._strongest({},values,draws,['Response','FNO','GINO'])
        self.assertEqual(row['control'],'FNO')
        self.assertEqual(row['ratio'],1.)
        self.assertEqual(row['ratio_hi95'],2.)
        self.assertEqual(set(reselected),{1.,2.})

    def test_reproducible_publication_and_no_foreign_json(self):
        sample(self.root,tasks=('CY','Lake','Transport','Pulse'))
        write(self.root/'policy.json',dict(ignore=True))
        out = self.root/'audit'
        tables = audit.generate(self.root,out,draws=160,seed=711)
        self.assertEqual({r['cohort'] for r in tables['ratios']},set(audit.COHORTS)|{'all'})
        stamp = json.loads((out/'audit.json').read_bytes())
        self.assertEqual(stamp['selected_fits'],72)
        self.assertNotIn('policy.json',stamp['input_sha256'])
        with (out/'contrasts.csv').open(encoding='utf8') as f:
            self.assertEqual(len(list(csv.DictReader(f))),len(tables['contrasts']))
        second = self.root/'recheck'
        self.assertEqual(tables,audit.generate(self.root,second,draws=160,seed=711))
        self.assertEqual((out/'audit.json').read_bytes(),(second/'audit.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'new report'):
            audit.generate(self.root,out,draws=160)

    def test_holdout_metadata_and_deterministic_ref(self):
        sample(self.root,tasks=['Pulse'])
        for p in self.root.glob('Pulse.*.*.json'):
            self.change(p.name,meta=dict(test_count=5,test_groups_sha256='c'*64))
        records,stamp = audit.read_panel(self.root,primary='Base',controls=['FNO'],
                                         tasks=['Pulse'],split='test')
        tables,policy = audit.analyze(records,stamp,draws=100)
        self.assertEqual(policy['holm_family_sizes'],{'final':1,'matched':0})
        self.assertEqual(len(tables['strongest']),1)
        self.assertIn('Holdout',audit.report(tables,stamp))
