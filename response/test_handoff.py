"""Offline tests. No CUDA initialization, worker launch or network access."""
import csv
import io
from contextlib import ExitStack, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import handoff as h


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.session = 'a'*32
        self.old = self.base/'previous'
        self.bridge = self.base/'dual'
        self.root = self.base/'data'
        self.output = self.base/'response_out'
        self.plan = self.base/'plan.json'
        self.state = self.base/'.response_out.handoff'
        for path in (self.old, self.bridge/self.session, self.root, self.old/'failure'):
            path.mkdir(parents=True)
        for path in (self.old/'coordinator.lock', self.bridge/'worker.lock', self.bridge/'coordinator.lock'):
            path.touch()
        self.args = ['--root', str(self.root), '--out', str(self.output), '--previous', str(self.old),
                     '--plan', str(self.plan), '--node', '0']
        h.publish(self.plan, {'jobs': [1]})
        self.progress = dict(stage='score', count=925, total=925, remaining=0, hosts=2, active={},
                             failed={}, pending_inputs=[], input_errors={}, import_error=None,
                             waiting=False, draining=False, deferred=[], bridge_session=self.session)
        h.publish(self.old/'stream_progress.json', self.progress)
        self.audit = dict(session=self.session, coordinator=dict(host='node0', pid=1000),
                          worker=dict(host='node1', pid=2000),
                          spec=dict(root=str(self.root), out=str(self.old), code={}, runtime={}, manifest=h.MATRIX))
        h.publish(self.old/f'bridge-{self.session}.json', self.audit)
        self.host = patch.object(h.socket, 'gethostname', return_value='node0')
        self.host.start()
        self.addCleanup(self.host.stop)

    def options(self, node=0):
        return SimpleNamespace(state=self.state, previous=self.old, root=self.root,
                               bridge=self.bridge, session=self.session, audit=self.audit,
                               plan=self.plan, out=self.output, node=node, poll=.005,
                               timeout=2, check=False, pid=1000)

    def test_check_live_run_has_no_side_effects(self):
        p = dict(self.progress, stage='fit', count=17, total=1321, remaining=1304)
        h.publish(self.old/'stream_progress.json', p)
        snapshot = {f:f.read_bytes() for f in self.base.rglob('*') if f.is_file()}
        output = io.StringIO()
        with patch.object(h, 'blocked', return_value='busy'), redirect_stdout(output), \
                patch.object(h.subprocess, 'run') as launch:
            self.assertEqual(h.main(self.args+['--check']), 0)
            launch.assert_not_called()
        self.assertIn('WAITING busy fit 17 / 1321', output.getvalue())
        self.assertFalse(self.state.exists())
        self.assertEqual(snapshot, {f:f.read_bytes() for f in self.base.rglob('*') if f.is_file()})

    def test_fail_closed(self):
        with patch.object(h, 'blocked', return_value=None), patch.object(h.subprocess,'run') as launch:
            for update in (dict(stage='fit'), dict(active={'k':0}), dict(failed={'k':'OOM'}),
                           dict(draining=True), dict(input_errors={'task':'err'}), dict(total=924),
                           dict(count=924), dict(remaining=1), dict()):
                h.publish(self.old/'stream_progress.json', dict(self.progress, **update))
                with self.subTest(update=update), self.assertRaises(ValueError):
                    h.main(self.args+['--check'])
            with self.assertRaisesRegex(ValueError, 'wrong node'):
                h.main(self.args[:-1]+['1', '--check'])
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                h.main(self.args+['--out',str(self.old/'nested'),'--check'])
            launch.assert_not_called()

    def test_live_pid_and_old_lock(self):
        import types
        fcntl = types.SimpleNamespace(LOCK_SH=1,LOCK_NB=4,flock=lambda *_:None)
        with patch.dict(sys.modules, fcntl=fcntl), patch.object(sys,'platform','test'), ExitStack() as stack:
            with patch.object(h.os,'kill',return_value=None) as kill:
                self.assertIn('PID', h.blocked(self.options(), stack))
                kill.assert_called_once_with(1000,0)
            with patch.object(h.os,'kill',side_effect=ProcessLookupError):
                self.assertIsNone(h.blocked(self.options(), stack))
            with patch.object(fcntl,'flock',side_effect=BlockingIOError):
                self.assertIn('busy', h.blocked(self.options(), stack))

    def test_pinned_production_matrix(self):
        a = self.options()
        with (h.SOURCE.parent/'atlas'/'matrix.csv').open(encoding='utf-8-sig',newline='') as f:
            ids = [r['id'] for r in csv.DictReader(f)]
        d = self.bridge/self.session
        for m in ('accepted','exited','stop'):
            (d/m).touch()
        h.publish(d/'start.json',self.audit)
        lock = dict(manifest=h.MATRIX, code={}, runtime={}, ids=ids, smoke=0)
        h.publish(self.old/'stream_lock.json', dict(lock,deferred=[]))
        pins = {}
        for t in h.TASKS:
            (self.root/t).mkdir()
            h.publish(self.root/t/'provenance.json', {'task':t})
            pins[t] = h.digest(self.root/t/'provenance.json')
            (self.old/(t+'.pin')).write_text(pins[t])
        h.publish(self.old/'lock.json',dict(lock,inputs=pins))
        (self.old/'report').mkdir()
        for f in ('freeze.json','report/coverage.csv','report/summary.md'):
            (self.old/f).touch()
        with patch.object(h,'audit_artifacts') as verify:
            proof = h.evidence(a, self.progress, True)
            self.assertIn('freeze.json',proof)
            self.assertEqual(len(verify.call_args.args[2]),925)
            (self.old/'CY.pin').write_text('changed')
            with self.assertRaisesRegex(ValueError,'pins'):
                h.evidence(a,self.progress,True)
            h.publish(d/'fatal.json',{'error':'broken'})
            with self.assertRaisesRegex(ValueError,'unclean'):
                h.evidence(a,self.progress,True)

    def test_frozen_receipts_and_report(self):
        tune, fit = 'tune.x','fit.exposure.y'
        for d in ('done','scored','scores','weights','report','state'):
            (self.old/d).mkdir()
        freeze = {}
        for key in (tune,fit):
            path = 'weights/'+key+'.pt'
            (self.old/path).write_bytes(b'weights')
            receipt = dict(key=key,val=.07,steps=800,smoke=False,sha256=h.digest(self.old/path))
            h.publish(self.old/'done'/(key+'.json'),receipt)
            freeze[key] = dict(receipt,path=path)
        exp = 'state/'+fit+'.500.pt'
        (self.old/exp).write_bytes(b'early weights')
        freeze[fit].update(path=exp,shared_step=500,sha256=h.digest(self.old/exp))
        h.publish(self.old/'freeze.json',freeze)
        score = self.old/'scores'/(fit+'.csv')
        score.write_text('score')
        h.publish(self.old/'scored'/(fit+'.json'),dict(key=fit,score=h.digest(score)))
        report = self.old/'report'
        (report/'issues.txt').touch()
        (report/'summary.md').write_text('# Atlas results\n')
        (report/'coverage.csv').write_text(f'id,scores,done\n{fit},True,True\n')
        for name in ('summary','per_seed','comparisons','noninferiority'):
            (report/(name+'.csv')).write_text('ok')
        for name in ('public','heldout','acquisition','efficiency'):
            (report/(name+'.pdf')).write_bytes(b'x'*35+b'%%EOF\n')
        def audit():
            h.audit_artifacts(self.old, {tune,fit}, {fit})
        audit()
        (report/'issues.txt').write_text('diagnostic')
        with self.assertRaisesRegex(ValueError,'report issues'):
            audit()
        score.write_text('corrupt')
        with self.assertRaisesRegex(ValueError,'invalid score'):
            audit()
        (self.old/exp).write_text('corrupt')
        with self.assertRaisesRegex(ValueError,'freeze mismatch'):
            audit()

    def test_gpu_failures(self):
        cards = [f'GPU-{i:036d}, NVIDIA A800 80GB PCIe' for i in range(4)]
        def result(lines):
            return SimpleNamespace(stderr='',stdout='\n'.join(lines))
        with patch.object(h.subprocess,'run',side_effect=[result(cards),result([])]):
            self.assertEqual(len(h.gpu_idle()),4)
        for bad, procs in ((cards,['99,GPU-x']), (cards[:3],[]), (cards[:1]*4,[]), (['ERROR'],[])):
            with patch.object(h.subprocess,'run',side_effect=[result(bad),result(procs)]), \
                    self.assertRaises(ValueError):
                h.gpu_idle()

    def test_two_party_release(self):
        import threading
        local = threading.local()
        self.state.mkdir()
        def meet(i):
            local.node = i
            return h.rendezvous(self.options(i), {'hash':'pinned'}, {'report':'ok'}, devices())
        def devices():
            return [4*local.node+j for j in range(4)]
        with patch.object(h,'gpu_idle',devices), \
                patch.object(h,'deployment',return_value={'hash':'pinned'}), \
                patch.object(h.socket,'gethostname',side_effect=lambda:'node'+str(local.node)), \
                ThreadPoolExecutor(2) as pool:
            r1,r2 = list(pool.map(meet, [0,1]))
            self.assertEqual(r1,r2)
            self.assertEqual([r['node'] for r in r1],[0,1])
        with patch.object(h,'gpu_idle',return_value=[0,1,2,3]), \
                patch.object(h,'deployment',return_value={'hash':'pinned'}), \
                self.assertRaisesRegex(ValueError,'inconsistent release'):
            h.rendezvous(self.options(0),{'hash':'pinned'}, {'report':'ok'},[0,1,2,3])
        with self.assertRaisesRegex(ValueError,'mismatch'):
            h.rendezvous(self.options(0),{}, {},[0,1,2,3])

    def test_fixed_command_and_nonzero_exit(self):
        self.state.mkdir()
        with patch.object(h,'blocked',return_value=None), patch.object(h,'evidence'), \
                patch.object(h,'gpu_idle',return_value=[]), patch.object(h,'rendezvous',return_value=[]), \
                patch.object(h.subprocess,'run',return_value=SimpleNamespace(returncode=33)) as launch, \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,'exit 33'):
            h.wait(self.options(),{})
        cmd = launch.call_args.args[0]
        self.assertEqual(cmd[:5],[sys.executable,'-B','-u','-m','response.run'])
        self.assertEqual(cmd[-6:],['--node','0','--nodes','2','--gpus','4'])
        self.assertNotIn('env',launch.call_args.kwargs)
        self.assertFalse((self.state/'finished-0.json').exists())


if __name__ == '__main__':
    unittest.main()
