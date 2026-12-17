"""Synthetic tests, including the complete prediction-before-label pipeline."""
import io
from pathlib import Path
import tempfile
import unittest

from . import center_exploratory as ce
from .center_exploratory import cc,np
from .test_hx_transport import data
from .test_cavity_equilibrium import fixture


def fake():
    train,queries,cfg,buffers,groups = {},{},dict(tasks={}),{},{}
    for task,(s,z) in [('HX',data()),('LDC',fixture())]:
        m = len(s['x'])
        c = s['y'].shape[2]
        ids = np.array([f'{task}-ref-{j}' for j in range(m)])
        train[task] = s,np.ones(c),ids
        queries[task] = z
        refs = []
        for seed in ce.SEEDS:
            ix = np.random.default_rng(seed).permutation(m)[:16]
            refs.append(dict(seed=seed,indices=ix.tolist(),groups_sha256=cc.sha(cc.encode(ids[ix].tolist()))))
        q = z['q'][0]
        x = z['x']
        group = np.array([f'{task}-query-{i}' for i in range(len(x))])
        groups[task] = cc.sha(cc.encode(group.tolist()))
        y = np.ones((len(x),len(q),c))
        a = io.BytesIO()
        np.savez(a,x=x,q=q,y=y,group=group)
        buffers[task] = a.getvalue()
        spec = dict(x=list(x.shape),q=list(q.shape),y=list(y.shape),groups=len(x))
        cfg['tasks'][task] = dict(references=refs,splits=dict(test=spec))
    return train,queries,cfg,buffers,groups


class PostHoc(unittest.TestCase):
    def test_joint_ledger_on_synthetic_data(self):
        train,queries,cfg,buffers,groups = fake()
        with tempfile.TemporaryDirectory() as scratch:
            tmp = Path(scratch)
            rows = ce.fit(tmp,cfg,train,queries)
            self.assertEqual(len(rows),110)
            errors = ce.grade(tmp,rows,cfg,train,buffers,groups)
            for t,(s,_,_) in train.items():
                self.assertEqual(errors[t].shape,(len(ce.ARMS[t]),5,len(queries[t]['x']),s['y'].shape[2]+1))
            with self.assertRaisesRegex(ValueError,'target objects'):
                ce.grade(tmp,rows,cfg,train,buffers,dict(groups,HX='incorrect'))
            with self.assertRaisesRegex(ValueError,'timing ledger'):
                ce.validate_timing(rows[:-1]+[rows[0]])
            bad = [dict(r) for r in rows]
            next(r for r in bad if r['model']=='no_flow_lifted')['sha256'] = '1'*64
            with self.assertRaisesRegex(ValueError,'equivalent LDC'):
                ce.validate_timing(bad)
            file = next(tmp.glob('*.npy'))
            file.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'prediction changed'):
                ce.grade(tmp,rows,cfg,train,buffers,groups)

    def test_bad_references_and_sensors(self):
        s,z = fixture()
        for arm in ce.ARMS['LDC']:
            with self.assertRaises(ValueError):
                ce.predict('LDC',arm,s,dict(z,y=None))
            with self.assertRaises(ValueError):
                ce.predict('LDC',arm,s,dict(z,sy=np.ones((1,1))))
        train,queries,cfg,_,_ = fake()
        cfg['tasks']['HX']['references'][0]['indices'] = [0]*16
        with self.assertRaisesRegex(ValueError,'changed reference panel'):
            ce.fit(None,cfg,train,queries)

    def test_equivalence_and_pairing(self):
        s,z = fixture()
        for a,b in ce.EQUAL:
            np.testing.assert_array_equal(ce.predict('LDC',a,s,z),ce.predict('LDC',b,s,z))
        v = np.random.default_rng(87).uniform(.4,2.,(1,5,19,4))
        names = ['control','no_flow','equilibrium','lifted_ridge']
        rows = list(ce.contrasts('LDC',names,np.concatenate([2*v,.5*v,v,v]),[0,1,2],501))
        self.assertEqual(len(rows),24)
        for r in rows:
            if r['control']=='control':
                for key in ('gain','lo','hi'):
                    self.assertAlmostEqual(r[key],.75 if r['model']=='no_flow' else .5)
                self.assertEqual(r['seed_wins'],5)
            if r['model']=='equilibrium' and r['control']=='lifted_ridge':
                self.assertEqual(r['seed_ties'],5)

    def test_disjoint_arms(self):
        for t,new in ce.ARMS.items():
            earlier = [*cc.ARMS[t],*ce.ex.MODELS[t],*ce.gc.center_control.ARMS,
                       *ce.gc.center_geometry.ARMS,*ce.gc.center_dual.ARMS,*ce.ex.NETS]
            self.assertTrue(set(new).isdisjoint(earlier))
            self.assertEqual(len(new),len(set(new)))


if __name__=='__main__':
    unittest.main()
