"""Local synthetic tests, independent of the Atlas training or score directories."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import mechanism_review as mr


def receipt(key, config='A'):
    return dict(key=key, smoke=False, sha256='a'*64, steps=1358, best_step=755,
                params=91, config=config, checks=5, seconds=600., val=.8,
                skipped_batches=[], updates=1358)


def put(path, data):
    path.write_text(json.dumps(data), encoding='utf8')


def fixture(root):
    rows = [dict(id='tune', task='HX', stage='tune', depends_on='', track='single',
                 seed='7', model='QPE', config='A'),
            dict(id='fit', task='HX', stage='fit', depends_on='tune', track='single',
                 seed='13', model='QPE', config='val_best'),
            dict(id='exp', task='HX', stage='fit', depends_on='fit', track='exposure',
                 seed='13', model='QPE', config='parent')]
    for d in ('done','scores','scored'):
        (root/d).mkdir()
    pins = dict.fromkeys(set(mr.CASES) | mr.TWIN, 'b'*64)
    put(root/'lock.json', dict(smoke=0, ids=[r['id'] for r in rows],
                               code={'atlas/train.py':'7'*64},inputs=pins,
                               manifest=mr.run.digest(mr.run.MATRIX)))
    frozen = {}
    for row in rows:
        key = row['id']
        item = receipt(key)
        put(root/'done'/(key+'.json'),item)
        item['path'] = f'weights/{key}.pt'
        if row['track']=='exposure':
            item.update(path='state/exp.1000.pt',shared_step=1000,sha256='1'*64)
        frozen[key] = item
        if row['stage']=='fit':
            path = root/'scores'/(key+'.csv')
            path.write_text('rmse\n1\n')
            put(root/'scored'/(key+'.json'),dict(key=key,score=mr.run.digest(path)))
    put(root/'freeze.json',frozen)
    return rows


class Review(unittest.TestCase):
    def test_export_barrier_and_score_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            rows = fixture(p)
            status, frozen = mr.verify(p,rows)
            self.assertTrue(status['files_present'])
            self.assertEqual(frozen['exp']['shared_step'],1000)
            (p/'scores'/'fit.csv').write_text('rmse\n0\n')
            with self.assertRaisesRegex(ValueError, 'changed score'):
                mr.verify(p,rows)
            (p/'freeze.json').unlink()
            self.assertFalse(mr.inventory(p,rows)['files_present'])
            with self.assertRaisesRegex(ValueError,'incomplete'):
                mr.verify(p,rows)

    def test_reject_wrong_freeze_or_development(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            rows = fixture(p)
            f = mr.read(p/'freeze.json')
            f['exp']['shared_step'] = 500
            put(p/'freeze.json', f)
            with self.assertRaisesRegex(ValueError,'changed freeze'):
                mr.verify(p, rows)
            lock = mr.read(p/'lock.json')
            put(p/'lock.json',dict(lock,smoke=20))
            with self.assertRaisesRegex(ValueError,'diagnostic'):
                mr.verify(p, rows)

    def test_actual_matrix_coverage(self):
        rows = [r for r in mr.run.manifest() if r['stage']=='fit']
        self.assertEqual(len(rows),925)
        main = Counter()
        for row in rows:
            for (task,layer,view,ctx), count in mr.expected_panels(row).items():
                if view=='main' and layer=='main' and ctx=='0':
                    main[row['track'], task] += 1
                    if task=='HX':
                        self.assertEqual(count,310)
                    if task=='LDC':
                        self.assertEqual(count,988)
        self.assertEqual(main['ablate','HX'],35)
        self.assertEqual(main['ablate','LDC'],0)
        self.assertEqual(main['exposure','LDC'],0)
        self.assertEqual(main['heldout','LDC'],30)
        self.assertEqual(main['joint','HX'],30)
        twin = mr.layers('Darcy')
        self.assertEqual(sum(twin.values()),3328)
        self.assertEqual(twin['null'],256)

    def test_unpaired_entities_and_missing_views(self):
        rows = [dict(task='AR', model=m, seed='13', id=m, stage='fit', track='single')
                for m in ('A','B')]
        def example(path):
            yield ('AR','main','main','0'),dict(cases=496),path.stem,np.ones(496)
        frozen = {'A':{},'B':{}}
        with patch.object(mr.report,'aggregate',side_effect=example):
            with self.assertRaisesRegex(ValueError,'missing score views'):
                mr.load_panels(Path('unused'),rows,frozen)
            for r in rows:
                r['track'] = 'exposure'
            with patch.object(mr.run,'digest',return_value='hash'), patch.object(
                    mr,'read',return_value={'score':'hash'}), self.assertRaisesRegex(
                    ValueError,'unpaired'):
                mr.load_panels(Path('unused'),rows,frozen)

    def test_real_evaluator_views_on_synthetic_inputs(self):
        from .test_evaluate import _Inspector, _fixture
        from .evaluate import evaluate
        from .train import Acquisition
        import torch
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            p = Path(d)
            _fixture(p,'AR',32)
            path = p/'synthetic.csv'
            model = Acquisition(_Inspector(),True)
            row = dict(id='demo',track='single',task='AR',model='QPE',seed='13')
            evaluate(model, row, p, path, 'cpu')
            seen = {key for key, *_ in mr.report.aggregate(path)}
            self.assertEqual(seen,set(mr.expected_panels(row)))

    def test_validation_rival_and_active_ablation(self):
        def series(loss, val):
            seed_results = {}
            for s in (13,29,47,71,101):
                metrics = dict(rmse=loss,deep=loss,worst_decile=loss,mean_bias=0.,
                               channel0=loss,channel1=loss,channel2=loss,channel3=loss)
                seed_results[s] = metrics,np.full(10,loss),dict(receipt('sample'),val=val)
            return seed_results
        panels = {
            ('single','HX','0'):dict(QPE=series(1.,.8),A=series(1.5,.3),B=series(.8,.5)),
            ('ablate','HX','0'):dict(NoGain=series(1.8,.5),NoClosure=series(2.,.5),
                                       FlatTree=series(.5,.5))}
        rows,seeds = mr.compare(panels, reps=200)
        self.assertEqual(len(seeds),25)
        result = {r['rival']:r for r in rows}
        self.assertTrue(result['A']['validation_winner'])
        self.assertTrue(result['B']['test_minimum'])
        self.assertEqual(result['A']['winning_seeds'],5)
        self.assertAlmostEqual(result['A']['channel3_gain'],1/3)
        self.assertEqual(result['NoGain']['evidence'],'inactive')
        self.assertEqual(result['NoClosure']['evidence'],'retain_candidate')
        self.assertEqual(result['FlatTree']['evidence'],'simplify_candidate')
        self.assertIn('LDC has neither',mr.overview(rows,dict(
            migration_log=False,imports_log=False,failure_logs=[])))


if __name__=='__main__':
    unittest.main()
