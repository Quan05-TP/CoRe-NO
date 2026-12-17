"""Synthetic archives only. Every ledger path is redirected before access."""
from contextlib import ExitStack
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import geometry_compare as gc
from .geometry_compare import (base, cc, ex, center_control, center_geometry, center_dual,
                               np, SEEDS)


class Statistics(unittest.TestCase):
    def test_crossed_draws_match_original_in_every_channel(self):
        x = np.random.default_rng(71).uniform(.5,1.5,size=(3,5,21,3))
        names = ['a','geometry','b']
        rows = list(gc.contrast('HX',names,x,[1,5],n=507))
        self.assertEqual(len(rows),6)
        for k in range(3):
            draws = base.boot(x[...,k],507)
            a,b = np.percentile(1.-draws[:,1]/draws[:,0],[2.5,97.5])
            row = rows[2*k]
            self.assertAlmostEqual(row['lo'],a)
            self.assertAlmostEqual(row['hi'],b)
            self.assertAlmostEqual(row['rmse'],x[1,:,:,k].mean())
            self.assertAlmostEqual(row['control_rmse'],x[0,:,:,k].mean())
            self.assertEqual(row['source_channel'],['',1,5][k])
            self.assertEqual(row['seed_wins'],int((x[1,:,:,k].mean(1)<x[0,:,:,k].mean(1)).sum()))

    def test_ties_and_stability(self):
        x = np.ones((2,5,4,2))
        x[1,:,0,0] = [2.,1.,1.,1.,.5]
        r,u = gc.contrast('HX',['geometry','other'],x,[3],n=255)
        self.assertEqual((r['seed_wins'],r['seed_ties'],r['control_seed_wins']),(1,3,1))
        self.assertEqual(r['seed_13_control_rmse'],1.25)
        self.assertEqual(r['target_wins'],1)
        self.assertFalse(r['stable'])
        self.assertEqual((u['seed_wins'],u['seed_ties'],u['gain']),(0,5,0.))
        with self.assertRaisesRegex(ValueError,'undefined'):
            list(gc.contrast('HX',['geometry','other'],0.*x,[3],n=3))

    def test_primal_dual_is_an_elementwise_check(self):
        x = np.ones((2,5,8,3))
        x[1,4,7,-1] += 1.e-7
        names = ['no_pool','dual_fixed']
        self.assertLess(gc.check_prior('S',names,x),1.e-6)
        # Offsetting discrepancies would be invisible after averaging.
        x[1,4,6:,2] += [-.01,.01]
        with self.assertRaisesRegex(ValueError,'no_pool and dual_fixed'):
            gc.check_prior('S',names,x)


class MockArchive(unittest.TestCase):
    """Use the actual base loader with the public panel dimensions and no field data."""
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.gpu,self.out = root/'gpu',root/'comparison'
        self.gpu.mkdir()
        for mod in (cc,ex,center_control,center_geometry,center_dual):
            folder = root/mod.__name__.split('.')[-1]
            folder.mkdir()
            stack.enter_context(patch.object(mod,'OUT',folder))
        stack.enter_context(cc.threadpoolctl.threadpool_limits(limits=1))
        tasks = {'HX':[1,3,4,5],'LDC':[0,1,2]}
        self.atlas = dict(audit_sha256=cc.sha(b'synthetic'))
        self.groups = {t:cc.sha(t.encode()) for t in tasks}
        refs = [dict(seed=s,indices=list(range(16))) for s in SEEDS]
        first = dict(seeds=SEEDS,batch=16,sensors=0,reference_count=16,draws=10000,metric='RMSE',
                     bootstrap_seed=607,tasks={t:dict(channels=c,references=refs) for t,c in tasks.items()})
        # Build the source-only extension policy before replacing the first panel hash.
        extension = ex.policy()
        stack.enter_context(patch.object(ex,'FIRST',cc.sha(cc.encode(first))))
        state = np.random.default_rng(17)
        common = {t:state.uniform(.3,2.,size=(5,n,1)) for t,n in [('HX',310),('LDC',988)]}

        def values(t,arms):
            weights = [dict(geometry=1.,no_pool=2.,dual_fixed=2.).get(m,1.5) for m in arms]
            y = common[t][None]*np.array(weights)[:,None,None,None]
            return np.repeat(y,len(tasks[t])+1,axis=3)

        for mod,policy,arms in ((cc,first,cc.ARMS),(ex,extension,ex.MODELS),
                                (center_control,center_control.plan(),center_control.ARMS),
                                (center_geometry,center_geometry.plan(),center_geometry.ARMS),
                                (center_dual,None,center_dual.ARMS)):
            folder = mod.OUT
            if policy is None:
                policy = center_dual.plan()  # reads only the redirected geometry plan
            cc.create(folder/'plan.json',policy)
            pin = cc.sha(cc.encode(policy))
            cc.create(folder/'started.json',dict(plan=pin,atlas=self.atlas))
            arrays,rows = {},[]
            for t in tasks:
                names = arms[t] if isinstance(arms,dict) else arms
                arrays[t] = values(t,names)
                for m in names:
                    for seed in SEEDS:
                        rows.append(dict(task=t,model=m,seed=seed,seconds=2.,cpu_seconds=1.,
                                         sha256=cc.sha(m.encode())))
            cc.table(folder/'timing.csv',rows)
            if mod is cc:
                cc.table(folder/'contrasts.csv',[dict(example=0)])
            filename = 'object_errors.npz' if mod is cc else 'errors.npz'
            np.savez(folder/filename,**arrays)
            hashes = {p.name:gc.run.digest(p) for p in folder.iterdir()}
            receipt = hashes if mod is cc else dict(sha256=hashes,groups=self.groups)
            cc.create(folder/'complete.json',receipt)

        records = {}
        for t in tasks:
            for net in ex.NETS:
                name,budget = net.split('.')
                for seed in SEEDS:
                    key = f'{t}.{name}.{seed}.{budget}'
                    records[key] = dict(key=key,steps=2000,seconds=90.1,params=100,
                                        inference_seconds=.1,model=net,task=t,seed=seed)
        np.savez(self.gpu/'errors.npz',**{t:values(t,ex.NETS) for t in tasks})
        cc.create(self.gpu/'manifest.json',dict(
            formal=self.atlas,plan_sha256=ex.FIRST,models=ex.NETS,channels=tasks,seeds=SEEDS,
            prediction_order=list(records),sensors=0,batch=16,metric='RMSE',tasks=list(tasks),
            shapes={t:[len(ex.NETS),5,len(common[t][0]),len(c)+1] for t,c in tasks.items()},
            trainer_sha256=extension['code']['recovery/center_gpu.py'],
            score_sha256='912d9705c2763cb5f91ce5a5af04ef17d678517943f4b49474420f6f03b47db6',
            records=records,records_sha256=cc.sha(cc.encode(records)),groups_sha256=self.groups,
            errors_sha256=gc.run.digest(self.gpu/'errors.npz')))

    def revise(self,folder,filename,edit):
        path = folder/filename
        obj = cc.record(path)
        edit(obj)
        path.write_bytes(cc.encode(obj))
        if filename!='complete.json':
            self.revise(folder,'complete.json',lambda d:d['sha256'].update({filename:gc.run.digest(path)}))

    def test_all_ledgers(self):
        self.assertEqual(gc.run.digest(center_geometry.OUT/'plan.json'),gc.GEOMETRY)
        self.assertEqual(gc.run.digest(center_dual.OUT/'plan.json'),gc.DUAL)
        gc.compare(self.gpu,self.out)
        receipt = cc.record(self.out/'complete.json')
        base.checked(self.out,receipt['sha256'],['models.csv','paired.csv','summary.md'])
        with (self.out/'models.csv').open(encoding='utf8',newline='') as f:
            models = list(csv.DictReader(f))
        with (self.out/'paired.csv').open(encoding='utf8',newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(models),89)
        self.assertEqual(len(rows),390)
        self.assertEqual(len(set((r['system'],r['control'],r['metric']) for r in rows)),390)
        self.assertTrue(all(r['model']=='geometry' and r['control']!='geometry' for r in rows))
        self.assertEqual({r['control'] for r in rows if r['system']=='HX'},
                         {m['model'] for m in models if m['system']=='HX'}-{'geometry'})
        self.assertTrue(all(r['seed_wins']=='5' for r in rows))
        for row in rows:
            want = .5 if row['control'] in ('dual_fixed','no_pool') else 1./3
            for key in ('gain','lo','hi'):
                self.assertAlmostEqual(float(row[key]),want)
        self.assertIn('no_pool and dual_fixed passed',(self.out/'summary.md').read_text(encoding='utf8'))
        with self.assertRaisesRegex(ValueError,'unused'):
            gc.compare(self.gpu,self.out)

    def test_refuse_altered_plan_even_with_new_receipt(self):
        self.revise(center_dual.OUT,'plan.json',lambda d:d.update(seeds=list(reversed(SEEDS))))
        with self.assertRaisesRegex(ValueError,'unrecognized plan'):
            gc.compare(self.gpu,self.out)
        self.assertFalse(self.out.exists())

    def test_reject_different_objects_or_gate(self):
        self.revise(center_geometry.OUT,'complete.json',lambda d:d['groups'].update(HX=cc.sha(b'wrong')))
        with self.assertRaisesRegex(ValueError,'object order'):
            gc.load(self.gpu)
        self.revise(center_geometry.OUT,'complete.json',lambda d:d.update(groups=self.groups))
        self.revise(center_dual.OUT,'started.json',lambda d:d.update(atlas={}))
        with self.assertRaisesRegex(ValueError,'Atlas receipt'):
            gc.load(self.gpu)

    def test_reject_bad_prediction_ledger(self):
        path = center_dual.OUT/'timing.csv'
        with path.open('a',encoding='utf8') as f:
            f.write('HX,dual_fixed,13,1,2,'+cc.sha(b'stale')+'\n')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            gc.load(self.gpu)
        self.revise(center_dual.OUT,'complete.json',lambda d:
                    d['sha256'].update({'timing.csv':gc.run.digest(path)}))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            gc.load(self.gpu)

    def test_reject_mislabeled_gpu_record(self):
        path = self.gpu/'manifest.json'
        obj = cc.record(path)
        obj['records'][obj['prediction_order'][0]]['seed'] = 29
        obj['records_sha256'] = cc.sha(cc.encode(obj['records']))
        path.write_bytes(cc.encode(obj))
        with self.assertRaisesRegex(ValueError,'GPU panel identity'):
            gc.load(self.gpu)


if __name__=='__main__':
    unittest.main()
