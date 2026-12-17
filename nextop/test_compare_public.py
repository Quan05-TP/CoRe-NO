"""Receipt-only fixtures for the public comparison. No fields or weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import compare_public as cp


def put(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    raw = cp.encoded(obj)
    path.write_bytes(raw)
    return cp.sha(raw)


def summary(prefix,t,n):
    values = [cp.sha((prefix+t+k).encode()) for k in ('groups','inputs','labels')]
    size = cp.POINTS.get(t,71)
    return {prefix+'_'+k:v for k,v in
            dict(count=n,groups_sha256=values[0],inputs_sha256=values[1],labels_sha256=values[2],
                 sha256=cp.sha(''.join(values).encode()),x_range=[3,3],q_range=[size,size]).items()}


def fixture(root):
    """One common queue and six task-specific extension queues."""
    budget = dict(batch=16,matched=200,seconds=30.,max_steps=None,train_count=8,val_count=3)
    spec = dict(tasks=list(cp.TASKS),seeds=list(cp.SEEDS),arms=list(cp.CORE),
                extra=cp.EXTRA,experts=cp.EXPERTS)
    panels = {t:dict(task=t,sensors=0,target_observations=0,group_overlap=0,data_seed=20261218,
                     validation='center' if t in ('HX','LDC') else 'atlas',
                     **summary('train',t,8),**summary('val',t,3)) for t in cp.TASKS}
    jobs,policies = {},{}
    queues = [('run1',list(cp.TASKS),list(cp.CORE))]
    queues.extend(('extension/'+t,[t],[*cp.EXTRA[t],*cp.EXPERTS[t]]) for t in cp.TASKS)
    for name,tasks,arms in queues:
        source = '/remote/'+name.replace('run','sr')
        folder = root/name
        policy = dict(tasks=tasks,arms=arms,seeds=list(cp.SEEDS),split='val',
                      data_seed=20261218,save_weights=True,**budget)
        pd = put(folder/'policy.json',policy)
        receipts = {}
        for t in tasks:
            put(folder/'panel'/(t+'.json'),panels[t])
            for a in arms:
                for s in cp.SEEDS:
                    key = f'{t}.{a}.{s}'
                    training = dict(params=3,steps=100,seconds=30.,setup=.1,cap=30.,batch=16,
                                    state_elements=7,peak_bytes=123)
                    err = {'FNO':.3,'QPE':.2,cp.EXPERTS[t][0]:.1}.get(a,1.)
                    value = dict(task=t,arm=a,seed=s,meta=panels[t],errors=[err]*3,
                                 sha256=cp.sha(key.encode()),matched_steps=200,
                                 matched_errors=None,**training)
                    receipts[key] = put(folder/(key+'.json'),value)
                    jobs[key] = dict(task=t,arm=a,seed=s,run=source,sha256=value['sha256'],
                                     receipt_sha256=receipts[key],training=training)
        cd = put(folder/'complete.json',dict(policy=pd,receipts=receipts))
        policies[source] = dict(policy=pd,complete=cd)
    lock = dict(version=1,policies=policies,budget=budget,jobs=jobs,panels=panels,**spec)
    pin = put(root/'publicseal.json',lock)
    hashes,receipts = {},{}
    for t in cp.TASKS:
        meta = dict(task=t,sampling=cp.SAMPLING,train_sha256=panels[t]['train_sha256'],
                    seal_sha256=pin,**summary('test',t,cp.COUNTS[t]))
        predictions = {}
        for k,j in jobs.items():
            if j['task']!=t:
                continue
            a,s = j['arm'],j['seed']
            scale = {'Kernel':.5,'Propagate':1.,cp.ROUTE[t]:.7}.get(a,2.)
            errors = (np.arange(1.,cp.COUNTS[t]+1)*scale*(1+s/100.)).tolist()
            predictions[k] = dict(prediction_sha256=cp.sha(('pred'+k).encode()),inference=.001)
            r = dict(task=t,arm=a,seed=s,errors=errors,meta=meta,sha256=j['sha256'],
                     matched_errors=None,**j['training'],**predictions[k])
            receipts[k] = put(root/'public'/(k+'.json'),r)
        inputs = {k:v for k,v in meta.items() if k.startswith('test_') and
                  k not in ('test_labels_sha256','test_sha256')}
        hashes[t] = cp.sha(cp.encoded(dict(task=t,seal_sha256=pin,inputs=inputs,records=predictions)))
    md = put(root/'manifest.json',dict(seal_sha256=pin,tasks=hashes))
    put(root/'public'/'complete.json',dict(seal_sha256=pin,manifest_sha256=md,
                                          receipts=receipts,**spec))
    return root/'public',[root/'run1',root/'extension']


def alter(path,**fields):
    return put(path,dict(json.loads(path.read_bytes()),**fields))


class PublicComparison(TestCase):
    def test_receipts_end_to_end(self):
        with TemporaryDirectory() as tmp,patch.dict(cp.COUNTS,{t:5 for t in cp.TASKS}):
            root = Path(tmp)
            public,runs = fixture(root)
            tables = cp.generate(public,runs,root/'review',draws=120)
            self.assertEqual(len(tables['comparisons']),96)
            self.assertEqual(len(tables['per_seed']),288)
            self.assertEqual(len(tables['aggregates']),32)
            self.assertEqual(len(tables['raw']),147)
            for r in tables['comparisons']:
                task = r['task']
                expected = ('Kernel' if r['selection']=='test_minimum' else
                            {'common10':'FNO','legacy12':'QPE'}.get(r['pool'],cp.EXPERTS[task][0]))
                self.assertEqual(r['control'],expected)
                self.assertEqual(r['primary'],'Propagate' if r['strategy']=='general' else cp.ROUTE[task])
                for k in ('lo95','hi95','crossed_lo95','crossed_hi95','sim_lo95','sim_hi95'):
                    self.assertAlmostEqual(r[k],r['ratio'])
                self.assertEqual(r['seed_wins'],3 if r['selection']=='validation' else 0)
            summary = (root/'review'/'summary.md').read_text(encoding='utf8')
            self.assertIn('previously used',summary)
            receipt = cp.read(root/'review'/'audit.json')[0]
            self.assertTrue(receipt['verified_forecast_commitments'])
            for name,pin in receipt['output_sha256'].items():
                self.assertEqual(cp.sha((root/'review'/name).read_bytes()),pin)
            with self.assertRaisesRegex(ValueError,'fresh output'):
                cp.generate(public,runs,root/'review',draws=120)
            with self.assertRaisesRegex(ValueError,'missing validation queue'):
                cp.load(public,runs[:1])
            with self.assertRaisesRegex(ValueError,'duplicate run'):
                cp.load(public,[runs[0],runs[0]])
            path = root/'run1'/'HX.FNO.29.json'
            alter(path,errors=[1.,2.,3.])
            with self.assertRaisesRegex(ValueError,'digest mismatch'):
                cp.load(public,runs)

    def test_prediction_rebinding_and_missing_jobs(self):
        with TemporaryDirectory() as tmp,patch.dict(cp.COUNTS,{t:4 for t in cp.TASKS}):
            public,runs = fixture(Path(tmp))
            key = 'HX.FNO.13'
            path = public/(key+'.json')
            new = alter(path,prediction_sha256='1'*64)
            done = public/'complete.json'
            doc,_ = cp.read(done)
            doc['receipts'][key] = new
            put(done,doc)
            with self.assertRaisesRegex(ValueError,'forecast commitment mismatch'):
                cp.load(public,runs)
            doc['receipts'].pop(key)
            put(done,doc)
            with self.assertRaisesRegex(ValueError,'incomplete or foreign'):
                cp.load(public,runs)

    def test_joint_family_and_equal_task_means(self):
        records,val = {},{}
        rng = np.random.default_rng(1000)
        for i,t in enumerate(cp.TASKS):
            val[t] = {a:float(a!='Kernel') for a in cp.arms(t)}
            for a in cp.arms(t):
                for s in cp.SEEDS:
                    v = rng.uniform(.5,1.5,5+i)
                    if a=='Propagate':
                        v *= 1+i/2
                    records[t,a,s] = dict(errors=v.tolist(),prediction_sha256='a'*64,
                                          seconds=1.,steps=10,params=5,setup=.1,inference=.05)
        selected = cp.choose(val)
        tables,radius = cp.analyze(val,selected,records,draws=250)
        self.assertGreater(radius,1.96)
        for r in tables['aggregates']:
            same = [z for z in tables['comparisons'] if
                    all(z[k]==r[k] for k in ('strategy','selection','pool'))]
            self.assertEqual(len(same),6)
            ratios = [z['ratio'] for z in same]
            expected = np.mean(ratios) if r['metric']=='arithmetic' else np.prod(ratios)**(1./6)
            self.assertAlmostEqual(r['ratio'],expected)
            self.assertLessEqual(r['sim_lo95'],expected)
            self.assertGreaterEqual(r['sim_hi95'],expected)
        for r in tables['comparisons']:
            if r['selection']=='test_minimum':
                pool = cp.pools(r['task'],r['primary'])[r['pool']]
                rows = [z for z in tables['pairs'] if z['task']==r['task'] and
                        z['primary']==r['primary'] and z['control'] in pool]
                for k in ('ratio','sim_lo95','sim_hi95'):
                    self.assertAlmostEqual(r[k],max(z[k] for z in rows))

    def test_plan_tracks_replay(self):
        from . import public_replay as replay
        self.assertEqual(list(cp.TASKS),replay.TASKS)
        self.assertEqual(list(cp.SEEDS),replay.SEEDS)
        self.assertEqual(list(cp.CORE),replay.CORE)
        self.assertEqual(cp.EXTRA,replay.EXTRA)
        self.assertEqual(cp.EXPERTS,{t:list(replay.EXPERTS[t]) for t in cp.TASKS})
        self.assertEqual(cp.COUNTS,replay.panel.COUNTS)
