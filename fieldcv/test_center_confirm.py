"""Synthetic checks only. Never accepts or opens an actual target dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import center_confirm as cc
import numpy as np


def write(path, value):
    path.write_bytes(cc.encode(value))


def sample_export(path):
    """A disposable manifest-sized fixture with no weights or score files."""
    rows = cc.run.manifest()
    path.mkdir()
    (path/'done').mkdir()
    (path/'scored').mkdir()
    h = '3'*64
    lock = dict(inputs={k:h for k in cc.DATASETS}, code={'atlas/train.py':h},
                manifest=cc.run.digest(cc.run.MATRIX),ids=[r['id'] for r in rows],smoke=0)
    frozen = {}
    for row in rows:
        k = row['id']
        config = row['config'] if row['stage']=='tune' else 'A'
        result = dict(key=k,config=config,smoke=False,steps=5000,best_step=1000,
                      params=100,checks=10,updates=5000,seconds=100,val=1.,sha256=h)
        write(path/'done'/(k+'.json'),result)
        if row['stage']=='fit':
            write(path/'scored'/(k+'.json'),dict(key=k,score=h))
        if row['track']=='exposure':
            frozen[k] = dict(result,path='state/'+k+'.5000.pt',shared_step=5000,sha256='2'*64)
        else:
            frozen[k] = dict(result,path='weights/'+k+'.pt')
    write(path/'lock.json',lock)
    write(path/'freeze.json',frozen)
    a = dict(files_present=True,freeze=True,lock=True,manifest=lock['manifest'],
             lock_sha256=cc.run.digest(path/'lock.json'),
             freeze_sha256=cc.run.digest(path/'freeze.json'),
             failure_logs=[],migration_log=False,imports_log=False)
    for key,n in [('done',1321),('scores',925),('scored',925)]:
        a[key] = dict(expected=n,present=n,missing=[],unexpected=[])
    write(path/'audit.json',a)
    return a


def dummy_training(root):
    pins = {}
    for task,(n,k,c) in {'HX':(30,40,4),'LDC':(32,42,3)}.items():
        folder = root/task
        folder.mkdir()
        f = folder/'train.npz'
        x = np.ones((n,30,3))
        q = np.tile([[.1,.1],[.9,.9]],(k//2,1))
        y = np.ones((n,k,c))
        np.savez(f,x=x,q=q,y=y,group=np.array(['tr'+str(i) for i in range(n)]))
        spec = dict(x=list(x.shape),q=list(q.shape),y=list(y.shape),groups=n,sha256=cc.run.digest(f))
        meta = dict(task=task,smoke_only=False,source_channels=list(range(c)),
                    splits=dict(train=spec,val=dict(sha256='2'*64),test=dict(sha256='3'*64)))
        path = folder/'provenance.json'
        write(path,meta)
        pins[task] = cc.run.digest(path)
    return pins


class ConfirmTests(TestCase):
    def test_train_only_pin_and_repeat(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = dummy_training(root)
            out = root/'frozen'
            with patch.object(cc,'OUT',out),patch.object(cc,'PROVENANCE',pins), \
                    patch.object(cc.ldc_profile,'orders',return_value=np.array([0.,0.,1.])):
                # Neither validation nor test files exist. Preparation must still work.
                h = cc.prepare(root)
                self.assertEqual(cc.locked(root,h)[0]['tasks']['LDC']['primary'],'lag_auto_pair')
                with self.assertRaises(FileExistsError):
                    cc.prepare(root)
                with self.assertRaises(ValueError):
                    cc.locked(root,'a'*64)
                with patch.object(cc,'pins',return_value={'wrong':'hash'}):
                    with self.assertRaises(ValueError):
                        cc.locked(root,h)
                bad = root/'audit.json'
                write(bad,{'files_present':True})
                with patch.object(cc,'target_inputs') as inputs:
                    with self.assertRaises(ValueError):
                        cc.score(root,root,bad,h)
                    inputs.assert_not_called()
                with patch.object(cc,'receipt_gate',return_value={'verified':True}), \
                        patch.object(cc,'target_inputs',side_effect=RuntimeError('simulated stop')):
                    with self.assertRaises(RuntimeError):
                        cc.score(root,root,bad,h)
                    self.assertTrue((out/'started.json').is_file())
                    with self.assertRaises(ValueError):
                        cc.score(root,root,bad,h)

    def test_complete_receipts_and_tamper(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'export'
            audit = root/'audit.json'
            original = sample_export(root)
            self.assertEqual(cc.receipt_gate(root,audit)['scored'],925)
            inventory = {k:v for k,v in original.items() if not k.endswith('_sha256')}
            write(audit,inventory)
            with self.assertRaises(ValueError):
                cc.receipt_gate(root,audit)
            write(audit,dict(original,freeze_sha256='0'*64))
            with self.assertRaises(ValueError):
                cc.receipt_gate(root,audit)
            write(audit,original)
            rec = next((root/'scored').glob('*.json'))
            saved = rec.read_bytes()
            write(rec,dict(key=rec.stem,score='bad'))
            with self.assertRaises(ValueError):
                cc.receipt_gate(root,audit)
            rec.write_bytes(saved)
            done = next((root/'done').glob('*.json'))
            write(done,dict(cc.record(done),val=.03))
            with self.assertRaises(ValueError):
                cc.receipt_gate(root,audit)

    def test_score_inputs_hide_truth(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'HX').mkdir()
            splits = {}
            for split in ('val','test'):
                path = root/'HX'/(split+'.npz')
                x = np.ones((2,3,5))
                q = np.array([[.45,.45],[.48,.48]])
                np.savez(path,x=x,q=q,y=np.array([object()]),group=np.array([split+'0',split+'1']))
                splits[split] = dict(sha256=cc.run.digest(path),x=list(x.shape),q=list(q.shape),groups=2)
            plan = {'tasks':{'HX':dict(splits=splits)}}
            queries,_ = cc.target_inputs(root,plan,{'HX':(None,None,['a','b'])})
            self.assertEqual(set(queries['HX']),cc.QUERY)
            self.assertEqual(queries['HX']['sy'].size,0)
            with self.assertRaises(ValueError):
                cc.target_inputs(root,plan,{'HX':(None,None,['a','test0'])})
            splits['test']['sha256'] = 'e'*64
            with self.assertRaises(ValueError):
                cc.target_inputs(root,plan,{'HX':(None,None,['a','b'])})

    def test_metrics_and_crossed_pairs(self):
        p = np.array([[[2.,4.],[2.,0.]]])
        v = cc.losses(p,np.zeros_like(p),np.array([2.,2.]))
        np.testing.assert_allclose(v,[[np.sqrt(1.5),1.,np.sqrt(2.)]])
        models = cc.ARMS['HX']
        a = np.arange(1,31,dtype=float).reshape(1,5,3,2)
        a = np.repeat(a,len(models),axis=0)
        a[1] *= 2
        timing = [dict(task='HX',model=m,seed=s,seconds=.01,cpu_seconds=.01)
                  for m in models for s in cc.SEEDS]
        rows = list(cc.summary('HX',a,timing,draws=50))
        self.assertEqual(rows[0]['primary_gain_pct'],0.)
        self.assertEqual(rows[2]['primary_seed_wins'],5)
        self.assertAlmostEqual(rows[2]['paired_lo95'],50.)
        self.assertAlmostEqual(rows[2]['paired_hi95'],50.)

    def test_all_predictors_use_identical_unlabelled_query_schema(self):
        with cc.threadpoolctl.threadpool_limits(limits=1):
            self.check_predictors()

    def check_predictors(self):
        rng = np.random.default_rng(99)
        for task,models in cc.ARMS.items():
            t = np.linspace(0,2*np.pi,42,endpoint=False)
            r = np.stack((.5+.43*np.cos(t),.5+.43*np.sin(t)),axis=1)
            inputs = rng.normal(size=(18,30,5))
            s = cc.hxldc_center.panel(inputs[:16],r)
            s['y'] = rng.normal(size=(16,len(r),4 if task=='HX' else 3))
            z = cc.hxldc_center.panel(inputs[16:],np.array([[.5,.51],[.52,.49]]))
            for m in models:
                with self.assertRaises(ValueError):
                    cc.predict(task,m,s,dict(z,y=1),0)
                result = cc.predict(task,m,s,z,0)
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(result.shape,(2,2,s['y'].shape[-1]))
