"""CPU-only simulations of an external, shared-filesystem Atlas bridge."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import unittest

from . import bridge_lanes as b


class Bridge(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.session = self.base/'shared'
        self.data = self.base/'data'
        self.out = self.base/'out'
        self.session.mkdir()
        (self.data/'HX').mkdir(parents=True)
        for directory in ('done','weights','scored','scores','failure'):
            (self.out/directory).mkdir(parents=True)
        self.source = self.data/'HX/provenance.json'
        self.source.write_text('source')
        (self.out/'HX.pin').write_text(b.run.digest(self.source))
        self.row = dict(id='test1',task='HX',stage='tune',track='single',depends_on='',
                        cap_A800_min='10', model='QPE')
        self.rows = {self.row['id']:self.row}
        self.job = dict(id=self.row['id'],lane=5,phase='fit')
        self.args = SimpleNamespace(out=self.out, root=self.data, lanes_per_gpu=5, defer=[],
                                    idle_minutes=0, poll_seconds=.05)
        for name in ('worker.heartbeat','coordinator.heartbeat'):
            (self.session/name).touch()

    def validate(self):
        return b.validate_job(self.job,self.rows,self.data,self.out,5)

    def test_only_manifest_pinned_ready_jobs(self):
        self.assertEqual(self.validate(),self.row)
        self.job['id']='fake'
        with self.assertRaises(KeyError):
            self.validate()
        self.job['id']=self.row['id']
        self.row['depends_on']='missing'
        with self.assertRaisesRegex(RuntimeError,'dependency'):
            self.validate()
        self.row['depends_on']=''
        self.source.write_text('changed')
        with self.assertRaisesRegex(RuntimeError,'unverified'):
            self.validate()

    def test_global_score_barrier(self):
        self.job.update(phase='score', lane=2)
        self.row.update(stage='fit')
        with self.assertRaisesRegex(RuntimeError,'freeze'):
            self.validate()
        (self.out/'freeze.json').touch()
        with self.assertRaisesRegex(RuntimeError,'scoring row'):
            self.validate()
        (self.out/'done/test1.json').touch()
        self.assertEqual(self.validate(),self.row)
        self.job['phase']='fit'
        with self.assertRaisesRegex(RuntimeError,'freeze'):
            self.validate()

    def test_invalid_lane(self):
        for lane in [20,-1,None,'0',True]:
            self.job['lane']=lane
            with self.assertRaisesRegex(RuntimeError,'invalid phase or lane'):
                self.validate()

    @staticmethod
    def execute(row, root, out, score):
        key = row['id']
        p = out/('scores' if score else 'weights')/(key+('.csv' if score else '.pt'))
        p.write_text('local data')
        result = dict(key=key,smoke=False)
        result['score' if score else 'sha256']=b.run.digest(p)
        b.put(out/('scored' if score else 'done')/(key+'.json'),result)
        return result

    def test_hash_and_fatal(self):
        rec = self.execute(self.row,self.data,self.out,False)
        self.assertEqual(b.verify_result(self.out,self.job,rec),rec)
        (self.out/'weights/test1.pt').write_text('changed')
        with self.assertRaisesRegex(RuntimeError,'changed artifact'):
            b.verify_result(self.out,self.job,rec)
        b.put(self.session/'fatal.json',dict(error='worker failed'))
        with self.assertRaisesRegex(RuntimeError,'worker failed'):
            b.remote_alive(self.session)

    def test_dual_layout(self):
        from . import train
        local = b.stream.pool_for
        for score in (False,True):
            used = 1 if score else 5
            def dispatch(args,rows,lock,guard,data,score):
                layout=b.run.worker_ranks(used)
                self.assertEqual(layout[:4*used],list(range(4))*used)
                self.assertEqual(layout[4*used:],list(range(4,4+4*used)))
                self.assertEqual(b.stream.pool_for(None,3,1),3)
                pool=b.stream.pool_for(None,4,1)
                self.assertEqual(pool.lane,0)
                self.assertEqual(pool.phase,'score' if score else 'fit')
                pool.shutdown()
                train.write({'lanes_per_gpu':2*used},self.out/'stream_progress.json')
                return 22
            with patch.object(b.stream,'pool_for',lambda fd,r,t:r):
                self.assertEqual(b.patched_dispatch(self.session,dispatch,self.args,[],{},None,None,score),22)
            self.assertIs(b.stream.pool_for,local)
            report=b.get(self.out/'stream_progress.json')
            self.assertEqual(report['lanes_per_gpu'],used)
            self.assertEqual(report['hosts'],2)

    def test_worker_process_lifecycle(self):
        # Simulate the second host only. GPU executor is replaced with CPU threads.
        def pool(fd,rank,threads):
            self.assertIn(rank,range(4))
            return ThreadPoolExecutor(1)
        self.row.update(stage='fit')
        with patch.object(b.stream,'pool_for',pool),patch.object(b.stream,'_job',self.execute), \
                patch.object(b.run,'manifest',return_value=[self.row]),ThreadPoolExecutor(1) as e:
            loop=e.submit(b.process_jobs,self.session,None,self.data,self.out,5)
            try:
                for phase in ('fit','score'):
                    if phase=='score':
                        (self.out/'freeze.json').touch()
                    remote=b.RemotePool(self.session,0,phase)
                    result=remote.submit(b.stream._job,self.row,self.data,self.out,phase=='score')
                    self.assertEqual(result.result(timeout=15)['key'],self.row['id'])
                    remote.shutdown()
            finally:
                (self.session/'stop').touch()
                loop.result(timeout=5)

    def test_main_cli(self):
        args=['bridge_lanes.py','coordinator','--bridge',str(self.session),'--',
              '--root','data','--prior','old','--drained-restart-qpe']
        with patch.object(sys,'argv',args),patch.object(b,'coordinator',return_value=0) as run:
            self.assertEqual(b.main(),0)
            run.assert_called_once_with(self.session.resolve(),args[5:],False)


if __name__=='__main__':
    unittest.main()
