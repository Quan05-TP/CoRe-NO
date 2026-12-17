"""Fixture-only checks of public replay and secondary response diagnostics."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import data, differences as d, holdout as h, public_replay as r


def _rows(task,label):
    rng = np.random.default_rng(444 if label=='train' else 445)
    c = r.panel.CHANNELS[task]
    q = rng.uniform(.4,.6,size=(6,2)).astype('f')
    return [dict(group=f'{task}.{label}.{i}', x=rng.normal(size=(4,8)).astype('f'),
                 q=q.copy(),w=np.ones(len(q),'f'), y=rng.normal(size=(len(q),c)).astype('f'),
                 sx=np.zeros((0,2),'f'),sy=np.zeros((0,1),'f')) for i in range(6)]


def _replace(p,record):
    p.write_bytes(h.canonical(record).encode())
    return h.sha(p.read_bytes())


class Components(unittest.TestCase):
    def test_mean_bias_varying_response_and_null(self):
        rng = np.random.default_rng(900)
        y = rng.normal(size=(14,6,3))
        w = np.arange(1,7)/21.
        bias = np.ones_like(y)*3
        stats,c,pairs = d._components(y+bias,y,w)
        self.assertAlmostEqual(stats['common_mse'],9.)
        self.assertAlmostEqual(stats['deviation_mse'],0.)
        self.assertAlmostEqual(stats['paired_gain'],1.)
        np.testing.assert_allclose(pairs,0.,atol=1.e-14)
        np.testing.assert_allclose(c['mse'],c['common_mse'])
        null = np.broadcast_to(y.mean(0),y.shape)
        stats,c,pairs = d._components(null,y,w)
        self.assertAlmostEqual(stats['pair_mse'],stats['truth_pair_energy'])
        self.assertAlmostEqual(stats['common_mse'],0.)
        self.assertAlmostEqual(stats['paired_gain'],0.)
        expected = np.sqrt(np.sum((y[::2]-y[1::2])**2*w[None,:,None],axis=(1,2))/6)
        np.testing.assert_allclose(pairs,expected)

    def test_no_seed_ensemble(self):
        y = np.ones((8,5,3))
        vals = {(arm,s):d._components(y+s,y,np.ones(5)/5)
                for arm in d.PRIMARY+d.CONTROLS for s in (-1,1)}
        with patch.object(d,'DRAWS',100):
            report,_ = d._summarize('HX',list(d.PRIMARY+d.CONTROLS),vals,[-1,1])
        for item in report.values():
            self.assertAlmostEqual(item['mse'],1.)
            self.assertIsNone(item['pair_R2_vs_zero_difference'])


class Replay(unittest.TestCase):
    def _patch(self,obj,key,value):
        p = patch.object(obj,key,value)
        p.start()
        self.addCleanup(p.stop)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self._patch(r,'CORE',['Propagate','QPE','FNO'])
        self._patch(r,'EXTRA',{t:['MeshDual','Continuity','ContinuityPRESS'] for t in d.TASKS})
        self._patch(r,'EXPERTS',{t:() for t in r.TASKS})
        self._patch(r,'SEEDS',[13,29])
        self._patch(r.panel,'COUNTS',{t:6 for t in r.TASKS})
        self._patch(data,'CENTERS',{t:(t+'N',6) for t in d.TASKS})
        self._patch(d,'DRAWS',128)
        self.events = []
        self.fixture = {t:(_rows(t,'train'),_rows(t,'query')) for t in r.TASKS}

        def panel(root,t,meta,labels):
            self.events.append((t,labels))
            train,rows = self.fixture[t]
            if not labels:
                rows = [dict(z,y=np.zeros_like(z['y'])) for z in rows]
            return train,rows

        self._patch(r,'_panel',panel)
        jobs,panels = {},{}
        lock = dict(version=1,jobs=jobs,arms=r.CORE,extra=r.EXTRA,experts={t:[] for t in r.TASKS},
                    tasks=r.TASKS,seeds=r.SEEDS,panels=panels,code=h._code())
        training = dict(params=0,steps=0,seconds=1.,setup=.1,cap=30.,batch=16,state_elements=3,
                        peak_bytes=None)
        for t in r.TASKS:
            panels[t] = dict(task=t,data_seed=data.DATA_SEED,sensors=0,target_observations=0,
                             group_overlap=0,**data._summary('train',self.fixture[t][0]))
            for arm in d._arms(lock,t):
                for seed in r.SEEDS:
                    jobs[f'{t}.{arm}.{seed}'] = dict(task=t,arm=arm,seed=seed,training=training,
                                                      sha256='1'*64)
        seal,pred,manifest,public = [base/n for n in ('seal.json','pred','manifest.json','public')]
        sid = h._write(seal,lock)
        for t in r.TASKS:
            folder = pred/t
            folder.mkdir(parents=True)
            train,rows = self.fixture[t]
            target = data._packed(rows,data.episodes.scales(train),'cpu')['y'].numpy()
            records = {}
            for key,job in r._keys(lock,t).items():
                f = folder/(key+'.npy')
                y = target+.25 if job['arm']=='Continuity' else .5*target
                np.save(f,y,allow_pickle=False)
                records[key] = dict(prediction_sha256=h.sha(f.read_bytes()),inference=.1)
            h._write(folder/'predictions.json',dict(task=t,seal_sha256=sid,
                                                    records=records,inputs=h._input_pin(rows)))
        mid = r.commit(seal,sid,pred,manifest)
        self.assertEqual(r.score(seal,sid,base,pred,manifest,mid,public),len(jobs))
        self.events.clear()
        cid = h.sha((public/'complete.json').read_bytes())
        self.args = dict(seal=seal,sha256=sid,pred=pred,root=base,manifest=manifest,digest=mid,
                         public=public,complete_sha256=cid,out=base/'summary.json')

    def test_success(self):
        digest = d.run(**self.args)
        self.assertEqual(self.events,[('HX',False),('LDC',False),('HX',True),('LDC',True)])
        report,_ = h._json(self.args['out'],digest)
        self.assertEqual(set(report['summary']),set(d.TASKS))
        for task in report['summary'].values():
            self.assertEqual(task['pairs'],3)
            self.assertAlmostEqual(task['arms']['Continuity']['common_mse'],.25**2)
            self.assertAlmostEqual(task['arms']['Continuity']['pair_mse'],0.)
        self.assertTrue(any(c['control']=='QPE' for c in report['comparisons']))
        self.assertNotIn('errors',report['summary']['HX'])
        with self.assertRaises(ValueError):
            d.run(**self.args)

    def test_bad_envelope_before_labels(self):
        for key in ('sha256','digest','complete_sha256'):
            with self.assertRaises(ValueError):
                d.run(**dict(self.args,**{key:'0'*64}))
        for path in (self.args['public']/'AR.QPE.13.json',
                     self.args['pred']/'AR'/'AR.QPE.13.npy',
                     self.args['pred']/'CY'/'predictions.json'):
            saved = path.read_bytes()
            path.write_bytes(saved+b' ')
            with self.assertRaises(ValueError):
                d.run(**self.args)
            path.write_bytes(saved)
        self.assertFalse(self.events)

    def test_grid_or_weight_or_overlap_before_labels(self):
        train,rows = self.fixture['LDC']
        for k,value in [('q',rows[0]['q'][::-1]),('w',rows[0]['w']*2),('group',train[0]['group'])]:
            old,rows[0][k] = rows[0][k],value
            with self.assertRaises(ValueError):
                d.run(**self.args)
            with self.assertRaises(ValueError):
                d._aligned(train,rows,'LDC',h._input_pin(rows))
            rows[0][k] = old
        self.assertFalse(any(read for _,read in self.events))

    def test_refingerprinted_wrong_scores_rejected(self):
        public = self.args['public']
        key = 'HX.QPE.13'
        path = public/(key+'.json')
        score,_ = h._json(path)
        score['errors'][0] += 1.
        complete,_ = h._json(public/'complete.json')
        complete['receipts'][key] = _replace(path,score)
        self.args['complete_sha256'] = _replace(public/'complete.json',complete)
        with self.assertRaisesRegex(ValueError,'score replay failed'):
            d.run(**self.args)
        self.assertFalse(self.args['out'].exists())


if __name__=='__main__':
    unittest.main()
