"""Small, entirely artificial development queues and public replay CLI checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from . import public_replay as replay


class MockFit(torch.nn.Module):
    """Use actual checkpoint machinery, but tiny states and no learned PDE solver."""
    def __init__(self,train,arm):
        super().__init__()
        self.register_buffer('bias',torch.zeros(1))
        if arm!='Kernel':
            self.scale = torch.nn.Parameter(torch.ones(1))

    def encode(self,b):
        if 'y' in b or b['sy'].numel() or b['sx'].numel():
            raise AssertionError('nonpublic field in prediction')
        return b['q']

    def forward(self,q):
        if self.training or torch.is_grad_enabled() or float(self.bias) not in (13,29):
            raise AssertionError('not replaying a saved inference state')
        return {'mean':(self.bias+q[...,:1]*getattr(self,'scale',1.)).expand(-1,-1,4)}


def load(path):
    return json.loads(path.read_bytes())


class PublicReplayTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base/'mock'
        self.lock = self.base/'seal.json'
        self.pred = self.base/'predictions'
        self.manifest = self.base/'committed.json'
        self.out = self.base/'scores'
        self.seeds = [13,29]
        self.tasks = ['PO','EL']
        self.core = ['Propagate','Kernel']
        self.extra = {'PO':['NoTrend'],'EL':['ModeOnly']}
        self.experts = {'PO':('XRIGNO',),'EL':('XGAOT',)}
        for mocked in (patch.multiple(replay,TASKS=self.tasks,CORE=self.core,
                                      EXTRA=self.extra,EXPERTS=self.experts,SEEDS=self.seeds),
                       patch.dict(replay.panel.COUNTS,{'EL':2,'PO':2}),
                       patch.object(replay.runner,'Fit',MockFit),
                       patch.object(replay.runner,'run',side_effect=AssertionError('training')),
                       patch.object(replay.panel,'labeled',wraps=replay.panel.labeled)):
            mocked.start()
            self.addCleanup(mocked.stop)
        self.data = {}
        for task in self.tasks:
            for split,count in [('train',4),('val',2),('test',2)]:
                for i in range(count):
                    self.put(task,split,i)
            self.data[task] = replay.data.get_data(self.root,task,'cpu',train_count=4,val_count=2)
        self.runs = [self.queue('core',self.tasks,self.core)]
        for task in self.tasks:
            self.runs.append(self.queue(task,[task],self.extra[task]+list(self.experts[task])))

    def put(self,task,split,i,*,labels=False,shift=0.):
        p = self.root/task/split/f'{i:05d}.npz'
        p.parent.mkdir(parents=True,exist_ok=True)
        rng = np.random.default_rng([i,self.tasks.index(task),('train','val','test').index(split)])
        m = 271 if split=='test' else 7
        row = dict(x=rng.random((6,8),dtype='f4'),q=rng.random((m,2),dtype='f4'),
                   w=np.arange(1,m+1,dtype='f4'),group=f'{task}.{split}.{i}',
                   sy=np.array([object()]),y8=np.array([object()]))
        row['x'][0,1]+=shift
        if split!='test' or labels:
            row['y'] = rng.random((m,replay.panel.CHANNELS[task]),dtype='f4')
        np.savez(p,**row)

    def queue(self,name,tasks,arms):
        h = replay.h
        root = self.base/name
        source = h._code()
        policy = dict(tasks=tasks,arms=arms,seeds=self.seeds,seconds=30.,batch=16,matched=200,
                      max_steps=None,train_count=4,val_count=2,split='val',save_weights=True,
                      data_seed=replay.data.DATA_SEED,gpu='mock',torch='fixture',cuda='fixture',
                      code={k:source[k] for k in (*h.CORE,*h.SHARED,'experts.py')})
        pin = h._write(root/'policy.json',policy)
        receipts = {}
        for task in tasks:
            train,_,meta = self.data[task]
            h._write(root/'panel'/(task+'.json'),meta)
            for arm in arms:
                for seed in self.seeds:
                    net = MockFit(train,arm)
                    net.bias.fill_(seed)
                    analytic = arm=='Kernel'
                    receipt = dict(task=task,arm=arm,seed=seed,meta=meta,slot=1,
                                   seconds=.3 if analytic else 30.02,setup=.1,cap=30.,batch=16,
                                   steps=0 if analytic else 240,params=0 if analytic else 1,
                                   matched_steps=200,matched_seconds=None if analytic else 25.,
                                   matched_errors=None if analytic else [.3,.4],inference=.02,
                                   peak_bytes=1000,state_elements=1 if analytic else 2,errors=[.2,.3])
                    with redirect_stdout(io.StringIO()):
                        replay.runner.save(root,receipt,net)
                    key = f'{task}.{arm}.{seed}'
                    receipts[key] = h.sha((root/(key+'.json')).read_bytes())
        h._write(root/'complete.json',dict(at=0.,policy=pin,receipts=receipts))
        return root

    def cli(self,*args):
        with patch.object(sys,'argv',['public_replay',*map(str,args)]), redirect_stdout(io.StringIO()) as out:
            replay.main()
        return out.getvalue().strip().splitlines()[-1]

    def seal(self):
        self.pin = self.cli('seal','--runs',*self.runs,'--sources',
                            *([replay.h.HERE]*len(self.runs)),'--out',self.lock)
        self.assertEqual(self.pin,replay.h.sha(self.lock.read_bytes()))

    def action(self,kind,out,*args):
        return self.cli(kind,'--seal',self.lock,'--sha256',self.pin,'--out',out,*args)

    def forecast(self,task):
        return self.action('forecast',self.pred,'--task',task,'--device','cpu','--root',self.root)

    def commit(self):
        self.digest = self.action('commit',self.manifest,'--pred',self.pred)
        self.assertEqual(self.digest,replay.h.sha(self.manifest.read_bytes()))

    def score(self):
        return self.action('score',self.out,'--manifest',self.manifest,'--digest',self.digest,
                           '--pred',self.pred,'--root',self.root)

    def predict_all(self):
        self.seal()
        for task in self.tasks:
            token = self.forecast(task)
            self.assertEqual(token,replay.h.sha((self.pred/task/'predictions.json').read_bytes()))
        self.commit()
        replay.panel.labeled.assert_not_called()
        # The initial fixture deliberately has no test labels at all.
        for task in self.tasks:
            for i in range(2):
                self.put(task,'test',i,labels=True)

    def test_cli_replays_all_declared_arms(self):
        self.predict_all()
        lock = load(self.lock)
        self.assertEqual(len(lock['jobs']),16)
        self.assertEqual(int(self.score()),16)
        self.assertEqual(replay.panel.labeled.call_count,2)
        done = load(self.out/'complete.json')
        self.assertEqual(done['seal_sha256'],self.pin)
        self.assertEqual(done['manifest_sha256'],self.digest)
        self.assertEqual(done['experts'],{t:list(self.experts[t]) for t in self.tasks})
        self.assertEqual(done['extra'],self.extra)
        self.assertEqual(done['arms'],self.core)
        self.assertEqual(set(done['receipts']),set(lock['jobs']))
        for key,job in lock['jobs'].items():
            p = self.out/(key+'.json')
            r = load(p)
            self.assertEqual(done['receipts'][key],replay.h.sha(p.read_bytes()))
            self.assertEqual(r['sha256'],job['sha256'])
            self.assertEqual(r['meta']['test_count'],2)
            self.assertEqual(r['meta']['test_q_range'],[256,256])
            self.assertNotIn('val_count',r['meta'])
            self.assertEqual(r['prediction_sha256'],
                             replay.h.sha((self.pred/job['task']/(key+'.npy')).read_bytes()))
            self.assertTrue(np.isfinite(r['errors']).all())
        records,stamp = replay.h.audit.read_panel(self.out,primary=self.core[0],controls=self.core[1:],
                                                  tasks=self.tasks,seeds=self.seeds,split='test')
        self.assertEqual(len(records),16)
        self.assertEqual(stamp['selected_fits'],8)
        with self.assertRaises(ValueError):
            self.score()
        changed = self.out/'EL.ModeOnly.29.json'
        changed.write_bytes(changed.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            replay.h._json(changed,done['receipts'][changed.stem])

    def test_reject_incomplete_or_tampered_development_receipt(self):
        last = self.runs.pop()
        with self.assertRaises(ValueError):
            self.seal()
        self.runs.append(last)
        receipt = last/'EL.XGAOT.29.json'
        receipt.write_bytes(receipt.read_bytes()+b' ')
        with self.assertRaises(ValueError):
            self.seal()
        self.assertFalse(self.lock.exists())
        replay.panel.labeled.assert_not_called()

    def test_reject_cross_queue_budget_drift(self):
        root = self.runs[-1]
        p,c = root/'policy.json',root/'complete.json'
        policy,complete = load(p),load(c)
        policy['batch'] *= 2
        p.write_text(json.dumps(policy),encoding='utf8')
        complete['policy'] = replay.h.sha(p.read_bytes())
        c.write_text(json.dumps(complete),encoding='utf8')
        with self.assertRaises(ValueError):
            self.seal()
        self.assertFalse(self.lock.exists())

    def test_changed_weight_after_seal(self):
        self.seal()
        w = self.runs[0]/'weights'/'PO.Kernel.13.pt'
        w.write_bytes(w.read_bytes()+b'x')
        with self.assertRaises(ValueError):
            self.forecast('PO')
        self.assertFalse((self.pred/'PO').exists())
        replay.panel.labeled.assert_not_called()

    def test_reject_changed_expert_plan_or_seal(self):
        self.seal()
        with patch.dict(replay.EXPERTS,{'PO':('OtherExpert',)}):
            with self.assertRaisesRegex(ValueError,'plan changed'):
                self.forecast('PO')
        self.lock.write_bytes(self.lock.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            self.forecast('EL')
        self.assertFalse(self.pred.exists())
        replay.panel.labeled.assert_not_called()

    def test_require_all_tasks_and_intact_prediction_files(self):
        self.seal()
        self.forecast('PO')
        with self.assertRaises(ValueError):
            self.commit()
        self.forecast('EL')
        p = self.pred/'EL'/'EL.ModeOnly.29.npy'
        p.write_bytes(p.read_bytes()+b'x')
        with self.assertRaises(ValueError):
            self.commit()
        self.assertFalse(self.manifest.exists())
        replay.panel.labeled.assert_not_called()

    def test_bad_commit_digest_or_changed_prediction_after_commit(self):
        self.predict_all()
        token,self.digest = self.digest,'f'*64
        with self.assertRaises(ValueError):
            self.score()
        replay.panel.labeled.assert_not_called()
        self.digest = token
        p = self.pred/'EL'/'EL.XGAOT.29.npy'
        p.write_bytes(p.read_bytes()+b'x')
        with self.assertRaises(ValueError):
            self.score()
        replay.panel.labeled.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_reject_changed_second_task_receipt_before_first_label(self):
        self.predict_all()
        p = self.pred/'EL'/'predictions.json'
        p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            self.score()
        replay.panel.labeled.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_tampered_public_inputs_do_not_publish(self):
        self.predict_all()
        self.put('EL','test',0,labels=True,shift=1.)
        with self.assertRaisesRegex(ValueError,'inputs'):
            self.score()
        self.assertFalse(self.out.exists())
