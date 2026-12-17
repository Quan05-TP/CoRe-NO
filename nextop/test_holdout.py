"""Replay protocol tests. All rows, queues, receipts and states are fixtures."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import holdout as h


def fake_inputs(task, split, seed, i):
    # Small random external token sets, never the synthetic PDE generator.
    rng = np.random.default_rng([seed,i,h.TASKS.index(task),('train','val','test').index(split)])
    m = h.synthetic.LENGTHS[split]
    return dict(x=rng.random((7,8)).astype('f4'), q=rng.random((m,2)).astype('f4'),
                w=np.ones(m,'f4'), sx=np.empty((0,2),'f4'), sy=np.empty((0,1),'f4'),
                group=f'fixture.{task}.{split}.{i}')


class FixtureModel(torch.nn.Module):
    def __init__(self, train, arm):
        super().__init__()
        self.register_buffer('offset', torch.zeros(1))
        if arm not in h.audit.STATIC:
            self.factor = torch.nn.Parameter(torch.ones(1))

    def encode(self, query):
        if 'y' in query or query['sy'].numel() or query['sx'].numel():
            raise AssertionError('nonpublic predictors')
        return query

    def forward(self, query):
        z = self.offset + query['q'][...,:1]*getattr(self,'factor',1.)
        return {'mean':z.expand(-1,-1,4)}


def replace(path, obj):
    path.write_text(h.canonical(obj), encoding='utf8')
    return h.sha(path.read_bytes())


class HoldoutTest(unittest.TestCase):
    def patched(self, obj, name, **kwargs):
        p = patch.object(obj, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def generate(self, task, split, seed, count):
        self.events.append(split)
        for i in range(count):
            row = fake_inputs(task, split, seed, i)
            row['y'] = row['q'][:,:1]+row['x'][0,3]
            yield row

    def queue(self, name, arms, source):
        root = self.base/name
        pins = h._code()
        code = {k:(h.sha((source/k).read_bytes()) if k.endswith('.py') else pins[k])
                for k in (*h.CORE,*h.SHARED)}
        policy = dict(split='val', data_seed=h.data.DATA_SEED, train_count=4, val_count=3,
                      tasks=list(h.TASKS), arms=list(arms), seeds=self.seeds, matched=200,
                      seconds=30, batch=16, max_steps=None, code=code,
                      gpu='fixture training GPU', torch='fixture', cuda='fixture')
        pd = h._write(root/'policy.json', policy)
        receipts = {}
        for task in h.TASKS:
            train, _, panel = h.data.get_data(None,task,'cpu',train_count=4,val_count=3)
            h._write(root/'panel'/(task+'.json'), panel)
            for arm in arms:
                for seed in self.seeds:
                    h.runner.seed_all(seed)
                    model = h.runner.Fit(train,arm)
                    if isinstance(model,FixtureModel):
                        model.offset.fill_(float(seed))
                    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    r = dict(task=task, arm=arm, seed=seed, meta=panel, slot=0, params=n,
                             steps=10 if n else 0, seconds=1., setup=.2, inference=.1,
                             matched_steps=200, matched_seconds=None, matched_errors=None,
                             cap=30, batch=16, peak_bytes=None, errors=[9.,8.,7.],
                             state_elements=sum(x.numel() for x in model.state_dict().values()))
                    key = f'{task}.{arm}.{seed}'
                    with redirect_stdout(io.StringIO()):
                        h.runner.save(root,r,model)
                    receipts[key] = h.sha((root/(key+'.json')).read_bytes())
        h._write(root/'complete.json', dict(at=0.,policy=pd,receipts=receipts))
        return root

    def setUp(self):
        self.events = []
        self.patched(h.synthetic,'solve',side_effect=AssertionError('real solve forbidden'))
        self.inputs = self.patched(h.synthetic,'inputs',side_effect=fake_inputs)
        self.generator = self.patched(h.synthetic,'generate',side_effect=self.generate)
        self.patched(h.runner,'run',side_effect=AssertionError('no retraining'))
        self.real = self._testMethodName=='test_real_modules_on_mock_rows'
        if not self.real:
            self.patched(h.runner,'Fit',new=FixtureModel)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base/'scores'
        self.lock = self.base/'frozen.json'
        self.seeds = [13] if self.real else [13,29]
        self.count = 4 if self.real else 8
        self.arms = ['Response','Base','Kernel']
        if self.real:
            self.arms.extend(['FNO','DeepONet'])
        old = self.base/'old'/'nextop'
        old.mkdir(parents=True)
        for name in h.CORE:
            suffix = b'\n# old runner\n' if name in ('runner.py','queue.py') else b''
            (old/name).write_bytes((h.HERE/name).read_bytes()+suffix)
        self.sources = [old.parent,h.HERE]
        self.runs = [self.queue('first',self.arms[1:],old),
                     self.queue('second',self.arms[:1],h.HERE)]
        self.events.clear()

    def seal(self, **kwargs):
        args = dict(runs=self.runs, sources=self.sources, arms=self.arms, seeds=self.seeds,
                    count=self.count, out=self.lock)
        return h.seal(**dict(args,**kwargs))

    def score(self, digest):
        return h.score(self.lock,digest,self.out,'cpu')

    def test_cli_and_prediction_barrier(self):
        predict = h.runner.predict
        def observe(model,public,batch):
            self.assertNotIn('test', self.events)
            self.assertNotIn('y',public)
            self.assertFalse(model.training)
            self.assertIn(float(model.offset),self.seeds)
            self.events.append('forecast')
            return predict(model,public,batch)
        self.patched(h.runner,'predict',side_effect=observe)
        with redirect_stdout(io.StringIO()) as result:
            h.main(['seal','--runs',*map(str,self.runs),'--sources',*map(str,self.sources),
                    '--arms',*self.arms,'--seeds','13','29','--count','8','--out',str(self.lock)])
        digest = result.getvalue().strip()
        self.assertEqual(self.events,[])
        lock = json.loads(self.lock.read_bytes())
        self.assertEqual(lock['queues'][str(self.runs[0].resolve())]['replay_source_changes'],
                         ['queue.py','runner.py'])
        with redirect_stdout(io.StringIO()):
            h.main(['score','--seal',str(self.lock),'--sha256',digest,
                    '--out',str(self.out),'--device','cpu'])
        self.assertEqual(self.events, (['train']+['forecast']*6)*2+['test','test'])
        done = json.loads((self.out/'complete.json').read_bytes())
        self.assertEqual(done['seal_sha256'],digest)
        self.assertEqual(len(done['receipts']),60)
        for rel, token in done['receipts'].items():
            self.assertEqual(h.sha((self.out/rel).read_bytes()), token)
        full, _ = h.audit.read_panel(self.out,split='test')
        for i, tag in enumerate(h.REGIMES):
            folder = self.out/'regimes'/tag
            part, stamp = h.audit.read_panel(folder,split='test')
            self.assertEqual(stamp['selected_fits'],12)
            for key, record in part.items():
                self.assertEqual(record['errors'],full[key]['errors'][i::4])
                self.assertEqual(record['meta']['source_indices'],[i,i+4])
                self.assertEqual(record['meta']['test_count'],2)
                self.assertNotIn('val_count',record['meta'])
                self.assertIsNone(record['matched_errors'])
        h.audit.generate(self.out,self.base/'review',**dict(lock['analysis'],draws=100))
        with self.assertRaises(ValueError):
            self.score(digest)

    def test_real_modules_on_mock_rows(self):
        self.score(self.seal())
        rows, _ = h.audit.read_panel(self.out,split='test')
        self.assertEqual(len(rows),2*len(self.arms))
        self.assertEqual(self.events,['train','train','test','test'])
        for key, r in rows.items():
            self.assertEqual(len(r['errors']),self.count)
            self.assertEqual(r['params']==0,key[1] in h.audit.STATIC)

    def test_reject_plan_and_incomplete_queue(self):
        for change in (dict(arms=['Base','Base']),dict(arms=['Base','FNO']),
                       dict(seeds=[13,47]),dict(seeds=[13,13]),dict(count=6),
                       dict(sources=[h.HERE,h.HERE]),dict(runs=self.runs[:1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.seal(**change)
        p = self.runs[0]/'complete.json'
        obj = json.loads(p.read_bytes())
        obj['receipts'].pop('Coated.Base.13')
        replace(p,obj)
        with self.assertRaisesRegex(ValueError,'incomplete development queue'):
            self.seal()
        self.assertFalse(self.lock.exists())
        self.assertEqual(self.events,[])

    def test_reject_changed_bytes_and_digest(self):
        pin = self.seal()
        with self.assertRaises(ValueError):
            self.score('0'*64)
        for path in [self.lock, self.runs[0]/'Coated.Base.13.json', self.runs[1]/'policy.json',
                     self.runs[0]/'panel'/'Pulse.json', self.sources[0]/'nextop'/'runner.py',
                     self.runs[0]/'weights'/'Coated.Base.13.pt',
                     self.runs[0]/'weights'/'Pulse.Kernel.29.pt']:
            with self.subTest(path=path):
                raw = path.read_bytes()
                path.write_bytes(raw+b' ')
                with self.assertRaises(ValueError):
                    self.score(pin)
                path.write_bytes(raw)
        self.assertEqual(self.events,[])
        self.assertFalse(self.out.exists())

    def test_wrong_state_even_if_fingerprinted(self):
        root = self.runs[0]
        key = 'Pulse.Kernel.29'
        p = root/'weights'/(key+'.pt')
        torch.save({'offset':torch.ones(1,dtype=torch.float64)}, p)
        r = root/(key+'.json')
        receipt = json.loads(r.read_bytes())
        receipt['sha256'] = h.sha(p.read_bytes())
        c = root/'complete.json'
        official = json.loads(c.read_bytes())
        official['receipts'][key] = replace(r,receipt)
        replace(c,official)
        with self.assertRaisesRegex(ValueError,'invalid tensor'):
            self.score(self.seal())
        self.assertNotIn('test', self.events)
        self.assertFalse(self.out.exists())

    def test_reject_changed_generator_before_labels(self):
        pin = self.seal()
        def changed(*args):
            row = fake_inputs(*args)
            row['x'][0,0] += 1.
            return row
        self.inputs.side_effect = changed
        with self.assertRaisesRegex(ValueError,'seal no longer matches'):
            self.score(pin)
        self.assertEqual(self.events,[])
        self.assertFalse(self.out.exists())

    def test_missing_static_state_and_mixed_budgets(self):
        for arm in ('Base','Kernel'):
            p = self.runs[0]/'weights'/f'Pulse.{arm}.13.pt'
            raw = p.read_bytes()
            p.unlink()
            with self.assertRaisesRegex(ValueError,'missing or linked file'):
                self.seal()
            p.write_bytes(raw)
        root = self.runs[1]
        p = root/'policy.json'
        c = root/'complete.json'
        policy = json.loads(p.read_bytes())
        policy['seconds'] += 1
        complete = json.loads(c.read_bytes())
        complete['policy'] = replace(p,policy)
        replace(c,complete)
        with self.assertRaisesRegex(ValueError,'mixed budgets'):
            self.seal()
        self.assertEqual(self.events,[])

    def test_training_label_drift_blocks_replay(self):
        pin = self.seal()
        def changed(task,split,seed,count):
            for r in self.generate(task,split,seed,count):
                if task=='Pulse' and split=='train':
                    r['y'][0,0] += .1
                yield r
        self.generator.side_effect = changed
        with self.assertRaisesRegex(ValueError,'training data differ'):
            self.score(pin)
        self.assertEqual(self.events,['train','train'])
        self.assertFalse(self.out.exists())

    def test_failure_during_scoring_does_not_publish_a_subset(self):
        pin = self.seal()
        def changed(task,split,seed,count):
            for r in self.generate(task,split,seed,count):
                if task=='Pulse' and split=='test':
                    r['group'] += '.drift'
                yield r
        self.generator.side_effect = changed
        with self.assertRaisesRegex(ValueError,'scoring input changed'):
            self.score(pin)
        self.assertEqual(self.events,['train','train','test','test'])
        self.assertFalse(self.out.exists())


if __name__=='__main__':
    unittest.main()
