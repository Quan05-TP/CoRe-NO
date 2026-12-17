"""Mock only. No benchmark inputs, reference solves or PDE predictions."""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import physics_audit as p, test_holdout as fixtures


class PhysicsTest(unittest.TestCase):
    def setUp(self):
        # Reuse the exact multi-queue, all-mock packets exercised by test_holdout.
        self.f = fixtures.HoldoutTest('test_cli_and_prediction_barrier')
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.pred = self.f.base/'physics'
        self.report = self.f.base/'known_equations.json'
        self.pin = self.f.seal()
        self.calls = []
        self.f.patched(p.coarse,'_solve',side_effect=AssertionError('no PDE execution'))
        self.f.patched(p.coarse,'predict',side_effect=self.mock_solver)

    def mock_solver(self, task, x, q, *, n):
        self.assertEqual(self.f.events,[])
        self.calls.append((task,n))
        self.assertEqual(x.shape,(self.f.count,7,8))
        # Match the independently generated mock field up to a known constant.
        field = (q[...,:1]+x[:,0,3,None,None]).astype('f8')
        field += (np.arange(len(x))[:,None,None]+1)/n
        cost = dict(task=task,n=n,objects=len(x),queries=q.shape[1],backend='CPU',
                    threads=1,dtype='float64',wall_seconds=.2,cpu_seconds=.18)
        return field,cost

    def commit_then_run(self):
        token = p.predict(self.f.lock,self.pin,self.pred)
        self.assertEqual(self.f.events,[])
        self.f.score(self.pin)
        self.f.events.clear()
        return token

    def test_cli_end_to_end(self):
        with redirect_stdout(io.StringIO()) as out:
            p.main(['predict','--seal',str(self.f.lock),'--sha256',self.pin,'--out',str(self.pred)])
        token = out.getvalue().strip()
        self.assertEqual(self.f.events,[])
        self.assertEqual(self.calls,[(t,n) for t in p.h.TASKS for n in (16,24)])
        self.f.score(self.pin)
        self.f.events.clear()
        with redirect_stdout(io.StringIO()) as out:
            p.main(['score','--pred',str(self.pred),'--test',str(self.f.out),
                    '--out',str(self.report),'--sha256',token])
        self.assertEqual(out.getvalue().strip(),p.sha(self.report.read_bytes()))
        self.assertEqual(self.f.events,['train','test','train','test'])
        self.assertEqual(len(self.calls),4)
        doc = json.loads(self.report.read_bytes())
        self.assertEqual(doc['seal_sha256'],self.pin)
        self.assertEqual(doc['prediction_manifest_sha256'],token)
        self.assertTrue(doc['external_prediction_digest_checked'])
        self.assertEqual(len(doc['results']),20)
        for r in doc['results']:
            ids = np.arange(1,self.f.count+1)
            if r['regime']!='all':
                ids = ids[p.h.REGIMES.index(r['regime'])::4]
            self.assertEqual(r['objects'],len(ids))
            self.assertAlmostEqual(r['physical_rmse'],float(ids.mean())/r['n'],places=10)
            self.assertAlmostEqual(r['error'],r['physical_rmse']/r['train_sd'],places=6)
        with self.assertRaisesRegex(ValueError,'fresh report'):
            p.score(self.pred,self.f.out,self.report)

    def test_refuse_uncommitted_or_changed_inputs(self):
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            p.predict(self.f.lock,'1'*64,self.pred)
        def changed(*args):
            row = fixtures.fake_inputs(*args)
            row['x'][0,0] += 1
            return row
        self.f.inputs.side_effect = changed
        with self.assertRaisesRegex(ValueError,'public input mismatch'):
            p.predict(self.f.lock,self.pin,self.pred)
        self.assertFalse(self.pred.exists())
        self.assertEqual(self.calls,[])
        self.assertEqual(self.f.events,[])

    def test_no_scoring_without_complete_comparison(self):
        token = p.predict(self.f.lock,self.pin,self.pred)
        with self.assertRaisesRegex(ValueError,'missing or linked file'):
            p.score(self.pred,self.f.out,self.report,token)
        self.f.score(self.pin)
        self.f.events.clear()
        bad = self.f.out/'regimes'/'joint'/'Pulse.Response.29.json'
        bad.write_bytes(bad.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            p.score(self.pred,self.f.out,self.report)
        self.assertFalse(self.report.exists())
        self.assertEqual(self.f.events,[])

    def test_reject_modified_forecast(self):
        self.commit_then_run()
        with self.assertRaisesRegex(ValueError,'external prediction digest'):
            p.score(self.pred,self.f.out,self.report,'0'*64)
        field = self.pred/'Pulse.24.f64'
        field.write_bytes(field.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'forecast changed'):
            p.score(self.pred,self.f.out,self.report)
        self.assertEqual(self.f.events,[])
        self.assertFalse(self.report.exists())

    def test_verify_labels_separately(self):
        self.commit_then_run()
        def drift(task,split,seed,count):
            for row in self.f.generate(task,split,seed,count):
                if split=='test':
                    row['y'][0,0] += .5
                yield row
        self.f.generator.side_effect = drift
        with self.assertRaisesRegex(ValueError,'holdout labels'):
            p.score(self.pred,self.f.out,self.report)
        self.assertEqual(self.f.events,['train','test'])
        self.assertFalse(self.report.exists())


if __name__=='__main__':
    unittest.main()
