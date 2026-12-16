"""CPU simulations of recovery from failed fitting or scoring."""
from pathlib import Path
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import recover_stream as r
from . import run


def put(p,data):
    p.write_text(json.dumps(data), encoding='utf8')


class Recovery(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.old = root/'prior'
        self.stage = root/'stage'
        self.stage.mkdir()
        self.source = root/'old_src'
        self.new = root/'new_src'
        for d in ('state','done','weights','scores','scored','failure'):
            (self.old/d).mkdir(parents=True)
        for src in (self.source, self.new):
            (src/'atlas').mkdir(parents=True)
            (src/'zero423').mkdir()
            (src/'atlas/qpe.py').write_text(src.name)
            (src/'atlas/train.py').write_text('unchanged')
            shutil.copyfile(run.MATRIX,src/'atlas/matrix.csv')
        (self.new/'atlas/recover_stream.py').write_text('recovery')
        (self.new/'atlas/test_new.py').write_text('test')
        self.args = SimpleNamespace(root=root/'data',prior=self.old,prior_code=self.source,
                                    out=root/'recovered',qpe_before=run.digest(self.source/'atlas/qpe.py'),
                                    qpe_after=run.digest(self.new/'atlas/qpe.py'))
        self.tasks = ['HX','LDC']
        self.rows = []
        def row(stage,track,task,depends):
            conf = 'A' if stage=='tune' else 'parent' if track=='exposure' else 'val_best'
            seed = '7' if stage=='tune' else '13'
            key = '.'.join([stage,track,task,'QPE',seed,conf])
            self.rows.append(dict(id=key,stage=stage,track=track,task=task,model='QPE',seed=seed,
                                  config=conf,depends_on=depends))
            return key
        self.tune = row('tune','single','HX','')
        self.fit = row('fit','single','HX',self.tune)
        self.exposure = row('fit','exposure','HX',self.fit)
        self.bad = row('tune','single','LDC','')
        self.runtime = dict(gpu=['A800']*4,lanes_per_gpu=3,torch='2.8',cuda='12.6')
        lock = dict(manifest=run.digest(run.MATRIX),smoke=0,runtime=self.runtime,
                    code=r.inventory(self.source),ids=[i['id'] for i in self.rows])
        put(self.old/'stream_lock.json',dict(lock,deferred=['LDC']))
        put(self.old/'lock.json',dict(lock,inputs={t:'f'*64 for t in self.tasks}))
        for t in self.tasks:
            (self.old/(t+'.pin')).write_text('f'*64)
        put(self.old/'import_request.json',[])
        put(self.old/'imported.json',dict(ledger=None))
        (self.old/'coordinator.lock').touch()
        self.progress = dict(failed={self.bad:'bad'},stage='fit',total=4,count=3,remaining=1,
                             active={},draining=False,deferred=[],pending_inputs=[],input_errors={},
                             import_error=None,lanes_per_gpu=3)
        put(self.old/'stream_progress.json',self.progress)
        put(self.old/'failure'/(self.bad+'.json'),dict(id=self.bad,phase='fit',error='bad'))
        self.save(self.tune)
        self.save(self.fit)
        self.save(self.exposure)
        self.milestone = self.old/'state'/(self.exposure+'.500.pt')
        torch.save({'theta':torch.zeros(3)},self.milestone)
        (self.old/'state'/(self.bad+'.pt')).write_bytes(b'no optimizer')
        for obj,name,value in [(run,'HERE',self.new/'atlas'),(r,'runtime',lambda n:self.runtime),
                               (r.stream_run,'verify_one',lambda root,task:'f'*64)]:
            p=patch.object(obj,name,value)
            p.start()
            self.addCleanup(p.stop)

    def save(self,key):
        weights = self.old/'weights'/(key+'.pt')
        torch.save({'theta':torch.ones(3)},weights)
        put(self.old/'done'/(key+'.json'),dict(config='A',steps=500,params=3,key=key,seconds=12.,
                                             checks=1,best_step=500,val=.1,smoke=False,
                                             skipped_batches=[],updates=500,sha256=run.digest(weights)))

    def migrate(self):
        return r.stage_run(self.args,self.stage,self.rows,self.tasks,self.progress)

    def drain(self):
        self.args.drained_restart_qpe = True
        (self.old/'DRAIN').touch()
        (self.old/'lock.json').unlink()
        (self.old/'imported.json').unlink()
        self.tasks.extend(['AR','CY','EL','PO'])
        (self.old/'AR.pin').write_text('f'*64)
        self.progress.update(draining=True,deferred=['LDC'],pending_inputs=['CY','EL','PO'])
        # Simulate a completed baseline tune+fit, a QPE ablation and an AR failure.
        (self.old/'failure'/(self.bad+'.json')).unlink()
        self.bad = self.bad.replace('.LDC.','.AR.')
        self.rows[-1].update(id=self.bad,task='AR')
        put(self.old/'failure'/(self.bad+'.json'),dict(id=self.bad,phase='fit',error='bad'))
        self.progress['failed'] = {self.bad:'bad'}
        self.baseline = self.tune.replace('.QPE.','.FNO.')
        self.baseline_fit = self.fit.replace('.QPE.','.FNO.')
        self.ablate = self.exposure.replace('.exposure.HX.QPE.','.ablate.HX.NoGain.')
        self.rows.extend([dict(self.rows[0],id=self.baseline,model='FNO'),
                          dict(self.rows[1],id=self.baseline_fit,model='FNO',depends_on=self.baseline),
                          dict(self.rows[2],id=self.ablate,track='ablate',model='NoGain')])
        for key in (self.baseline,self.baseline_fit,self.ablate):
            self.save(key)
        self.progress.update(total=7,count=6,remaining=1)
        put(self.old/'stream_progress.json',self.progress)
        put(self.old/'stream_lock.json',dict(r.record(self.old,'stream_lock.json'),
                                            ids=[x['id'] for x in self.rows]))

    def test_drained_early(self):
        self.drain()
        self.assertEqual(self.migrate(),3)
        ledger = r.record(self.stage,'migration.json')
        self.assertEqual(set(ledger['excluded']),{self.tune,self.fit,self.exposure,self.ablate})
        self.assertEqual(set(ledger['copied']),{self.baseline,self.baseline_fit})
        self.assertEqual(ledger['new_lock']['deferred'],[])
        self.assertEqual(ledger['pending_inputs'],['CY','EL','PO'])
        self.assertEqual(set(ledger['inputs']),{'HX','LDC','AR'})
        self.assertFalse((self.stage/'lock.json').exists())
        self.assertFalse((self.stage/'imported.json').exists())
        self.assertFalse((self.stage/'DRAIN').exists())
        self.assertFalse(list((self.stage/'state').iterdir()))
        self.assertTrue((self.old/'weights'/(self.tune+'.pt')).is_file())
        self.assertEqual(set(p.stem for p in (self.stage/'done').iterdir()),
                         {self.baseline,self.baseline_fit})

    def test_drained_final(self):
        self.progress.update(draining=True)
        (self.old/'DRAIN').touch()
        self.args.drained_restart_qpe = True
        self.assertEqual(self.migrate(),3)
        self.assertTrue((self.stage/'lock.json').is_file())
        self.assertEqual(r.record(self.stage,'imported.json'),{'ledger':None})
        self.assertFalse(list((self.stage/'done').iterdir()))

    def test_require_drain_marker(self):
        self.drain()
        (self.old/'DRAIN').unlink()
        with self.assertRaisesRegex(ValueError,'source not drained'):
            self.migrate()

    def test_drained_active_or_invalid(self):
        self.drain()
        for field,value in [('active',{self.tune:0}),('input_errors',{'PO':'invalid'}),
                            ('import_error','broken'),('draining',False),('stage','score')]:
            old = self.progress[field]
            self.progress[field] = value
            with self.assertRaisesRegex(ValueError,'source not drained'):
                self.migrate()
            self.progress[field] = old

    def test_drained_mismatched_pin(self):
        self.drain()
        self.progress['pending_inputs'].remove('CY')
        with self.assertRaisesRegex(ValueError,'pending input mismatch'):
            self.migrate()

    def test_drained_wrong_dependency_data(self):
        self.drain()
        (self.old/'HX.pin').unlink()
        self.progress['pending_inputs'] = ['CY','EL','HX','PO']
        with self.assertRaisesRegex(ValueError,'without verified data'):
            self.migrate()

    def test_ordinary_recovery_rejects_drain(self):
        self.drain()
        self.args.drained_restart_qpe = False
        with self.assertRaisesRegex(ValueError,'source not settled'):
            self.migrate()

    def test_drained_nonempty_request(self):
        self.drain()
        put(self.old/'import_request.json',['/other'])
        with self.assertRaisesRegex(ValueError,'shard imports unsupported'):
            self.migrate()

    def test_success(self):
        self.assertEqual(self.migrate(),3)
        self.assertEqual(len(list((self.stage/'done').glob('*.json'))),3)
        evidence = r.record(self.stage,'migration.json')
        self.assertEqual(evidence['new_lock']['deferred'],[])
        self.assertEqual(evidence['copied'][self.exposure]['milestones']['500'],run.digest(self.milestone))
        self.assertEqual(len(list((self.stage/'state').iterdir())),1)
        (self.stage/'weights'/(self.fit+'.pt')).write_bytes(b'changed')
        self.assertGreater((self.old/'weights'/(self.fit+'.pt')).stat().st_size,7)
        self.assertFalse((self.stage/'freeze.json').exists())

    def test_foreign_source(self):
        (self.new/'atlas/train.py').write_text('wrong')
        with self.assertRaisesRegex(ValueError,'other prior sources'):
            self.migrate()

    def test_bad_prior_sources(self):
        (self.source/'atlas/unlisted.py').write_text('wrong')
        with self.assertRaisesRegex(ValueError,'prior source'):
            self.migrate()

    def test_bad_qpe(self):
        self.args.qpe_after='f'*64
        with self.assertRaisesRegex(ValueError,'QPE'):
            self.migrate()

    def test_data_changed(self):
        (self.old/'LDC.pin').write_text('e'*64)
        with self.assertRaisesRegex(ValueError,'input pin'):
            self.migrate()

    def test_unrecognized_id(self):
        put(self.old/'done/x.json',dict(key='x'))
        with self.assertRaisesRegex(ValueError,'foreign artifact'):
            self.migrate()

    def test_wrong_weight(self):
        (self.old/'weights'/(self.tune+'.pt')).write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError,'digest'):
            self.migrate()

    def test_wrong_config(self):
        source=self.old/'done'/(self.fit+'.json')
        put(source,dict(json.loads(source.read_text()),config='B'))
        with self.assertRaisesRegex(ValueError,'wrong config'):
            self.migrate()

    def test_bad_milestone(self):
        torch.save({'theta':torch.zeros(4)},self.milestone)
        with self.assertRaisesRegex(ValueError,'milestone'):
            self.migrate()

    def test_scoring_failure(self):
        self.save(self.bad)
        run.freeze(self.rows,self.old)
        self.progress.update(stage='score',total=2,count=1,remaining=1,
                             lanes_per_gpu=1,failed={self.exposure:'bad score'})
        put(self.old/'stream_progress.json',self.progress)
        put(self.old/'failure'/(self.exposure+'.json'),
            dict(id=self.exposure,phase='score',error='bad score'))
        score = self.old/'scores'/(self.fit+'.csv')
        score.write_text('old score')
        put(self.old/'scored'/(self.fit+'.json'),dict(key=self.fit,score=run.digest(score)))
        self.assertEqual(self.migrate(),3)
        for d in ('scores','scored','failure'):
            self.assertFalse(list((self.stage/d).iterdir()))
        self.assertFalse((self.stage/'freeze.json').exists())
        self.assertEqual(len(list((self.stage/'done').iterdir())),4)

    def test_refuse_preexisting_score(self):
        (self.old/'scores'/(self.fit+'.csv')).write_text('forbidden')
        with self.assertRaisesRegex(ValueError,'unexpected score'):
            self.migrate()

    @unittest.skipUnless(os.name=='posix','requires Linux flock')
    def test_skip_success(self):
        put(self.old/'stream_progress.json',dict(failed={}))
        self.assertEqual(r.recover(self.args),0)
        self.assertFalse(self.args.out.exists())

    @unittest.skipUnless(os.name=='posix','requires Linux flock')
    def test_publication(self):
        from . import episodes
        with patch.object(run,'manifest',return_value=self.rows),patch.object(episodes,'TASKS',self.tasks), \
                patch.object(r.stream_run,'launch',return_value=0) as start:
            self.assertEqual(r.recover(self.args),0)
            start.assert_called_once()
        self.assertEqual(self.args.lanes_per_gpu,3)
        self.assertTrue((self.args.out/'migration.json').is_file())


if __name__=='__main__':
    unittest.main()
