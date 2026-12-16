"""Simulation of streaming, ownership, restart and score barriers without a GPU."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import stream_run as s
from .episodes import PUBLIC
from .run import digest, manifest


def row(key, task, deps='', track='single'):
    return dict(id=key, task=task, depends_on=deps, track=track, model='QPE',
                cap_A800_min='10', stage='fit' if deps else 'tune')


class Streaming(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root/'out'
        for d in ['done','weights','failure','scores','scored']:
            (self.out/d).mkdir(parents=True)
        self.args = SimpleNamespace(root=self.root, out=self.out, defer=[], lanes_per_gpu=2,
                                    poll_seconds=.002, idle_minutes=.001)
        self.lock = dict(runtime=dict(gpu=['test']*4))
        self.data = SimpleNamespace(tasks=['LDC','HX'], pins={'LDC':'a','HX':'b'},
                                    poll=lambda: None, errors={})
        self.calls = []
        self.fail = set()
        self.patch('pool_for', lambda *a:ThreadPoolExecutor(1))
        self.patch('_job', self.job)

    def patch(self, key, value):
        obj = patch.object(s, key, value)
        obj.start()
        self.addCleanup(obj.stop)

    def job(self, item, root, out, score):
        key = item['id']
        self.calls.append(key)
        if key in self.fail:
            raise RuntimeError('simulated failed worker')
        if score:
            path = out/'scores'/(key+'.csv')
            path.write_text('scores')
            rec = dict(key=key, score=digest(path))
        else:
            path = out/'weights'/(key+'.pt')
            path.write_text(key)
            rec = dict(key=key, smoke=False, sha256=digest(path))
        (out/('scored' if score else 'done')/(key+'.json')).write_text(json.dumps(rec))
        return rec

    def execute(self, rows, score=False):
        return s.dispatch(self.args,rows,self.lock,None,self.data,score)

    def test_domains(self):
        items = manifest()
        joint = next(r for r in items if r['track']=='joint' and r['stage']=='tune')
        held = next(r for r in items if r['track']=='heldout' and r['stage']=='tune' and r['task']=='flow')
        self.assertFalse(s.ready(joint,set(),set(PUBLIC)-{'PO'},set()))
        self.assertTrue(s.ready(joint,set(),set(PUBLIC),{'HX'}))
        self.assertFalse(s.ready(held,set(),{'HX','EL'},set()))
        self.assertTrue(s.ready(held,set(),{'HX','EL','PO'},set()))
        self.assertFalse(s.ready(row('x','HX'),set(),{'HX'},{'HX'}))

    def test_missing_data_can_arrive_during_training(self):
        self.data.pins.pop('HX')
        def refresh():
            if 'LDC' in self.calls:
                self.data.pins['HX'] = 'b'
        self.data.poll = refresh
        rows = [row('HX','HX'),row('LDC','LDC'),row('final','HX','HX|LDC')]
        self.assertEqual(self.execute(rows),0)
        self.assertEqual(self.calls,['LDC','HX','final'])
        self.assertEqual(self.execute(rows),0)
        self.assertEqual(len(self.calls),3)
        self.assertEqual(s.read(self.out/'lock.json')['inputs'],self.data.pins)

    def test_defer_and_release(self):
        self.args.defer = ['HX']
        rows = [row('LDC','LDC'),row('HX','HX')]
        self.assertEqual(self.execute(rows),75)
        self.assertEqual(self.calls,['LDC'])
        (self.out/'import_request.json').write_text('[]')
        self.assertEqual(self.execute(rows),0)
        self.assertEqual(self.calls,['LDC','HX'])
        self.assertEqual(self.execute(rows),0)
        self.assertEqual(self.calls,['LDC','HX'])

    def test_reject_foreign_receipts(self):
        directory = self.root/'source'
        (directory/'done').mkdir(parents=True)
        (directory/'done/LDC.json').write_text('{}')
        (self.out/'import_request.json').write_text(json.dumps([str(directory)]))
        rows = [row('LDC','LDC'),row('HX','HX')]
        with self.assertRaisesRegex(ValueError,'outside'):
            s.imports(self.out,{'HX'},rows,self.data.pins,self.lock,'test')

    def test_error_does_not_block_other_rows(self):
        rows = [row('a','HX'),row('b','LDC'),row('c','HX','a'),row('d','LDC','b')]
        self.fail.add('a')
        with patch.object(s.traceback,'print_exc'):
            self.assertEqual(self.execute(rows),1)
        self.assertEqual(set(self.calls),{'a','b','d'})
        self.assertTrue((self.out/'failure/a.json').is_file())
        self.fail.clear()
        self.calls.clear()
        self.assertEqual(self.execute(rows),0)
        self.assertEqual(self.calls,['a','c'])

    def test_drain_and_scoring(self):
        rows = [row('tune','HX'),row('fit','HX','tune')]
        (self.out/'DRAIN').touch()
        self.assertEqual(self.execute(rows),75)
        self.assertFalse(self.calls)
        (self.out/'DRAIN').unlink()
        self.assertEqual(self.execute(rows),0)
        with self.assertRaisesRegex(ValueError,'before freeze'):
            self.execute(rows,score=True)
        (self.out/'freeze.json').write_text('{}')
        self.assertEqual(self.execute(rows,score=True),0)
        self.assertEqual(self.calls,['tune','fit','fit'])
        (self.out/'scores/fit.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError,'changed score'):
            self.execute(rows,score=True)

    def test_pins_verified_on_restart(self):
        (self.out/'HX.pin').write_text('before')
        with patch.object(s,'verify_one',return_value='after'):
            with self.assertRaisesRegex(ValueError,'pinned data'):
                s.Inputs(self.root,self.out,['HX'],None)


if __name__=='__main__':
    unittest.main()
