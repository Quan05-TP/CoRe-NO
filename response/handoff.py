"""Gate a two-host response run on a completed, quiescent Atlas bridge session."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import uuid


MATRIX = '257bf24426a0c4271a8508d9b80becddfabef25252c895840746351df734d015'
ORDER = '357b236029e775dfaf4c7ff165ad1235387560e4f7aa271be967bbf3b30087d0'
TASKS = set('AR CY HX LDC EL PO Lake Darcy Transport'.split())
SOURCE = Path(__file__).resolve().parent


def require(ok, why):
    if not ok:
        raise ValueError('handoff: '+why)


def regular(path):
    require(path.is_file() and path.resolve() == path, 'missing or indirect file '+str(path))
    return path


def read(path):
    return json.loads(regular(path).read_text(encoding='utf8'))


def digest(path):
    h = hashlib.sha256()
    with regular(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def publish(path, obj):
    tmp = path.with_name('.'+uuid.uuid4().hex)
    with tmp.open('x', encoding='utf8') as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True)
    tmp.replace(path)


def audit_report(folder, fits):
    require(not regular(folder/'issues.txt').read_bytes(), 'report issues')
    require(regular(folder/'summary.md').read_text(encoding='utf8').startswith('# Atlas results\n'),
            'missing final Atlas report')
    with regular(folder/'coverage.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(fits) and {r['id'] for r in rows} == fits and
            all(r['done'] == r['scores'] == 'True' for r in rows), 'report coverage')
    for name in ('summary.csv', 'per_seed.csv', 'comparisons.csv', 'noninferiority.csv'):
        require(regular(folder/name).stat().st_size > 1, 'empty '+name)
    # Atlas writes summary.md before plotting. The four panels are present in
    # the full matrix. An interrupted final save must not count as completion.
    for name in ('public', 'heldout', 'acquisition', 'efficiency'):
        with regular(folder/(name+'.pdf')).open('rb') as f:
            f.seek(-32, 2)
            require(f.read().rstrip().endswith(b'%%EOF'), 'unfinished figure '+name)


def audit_artifacts(old, ids, fits):
    frozen = read(old/'freeze.json')
    require(set(frozen) == ids, 'incomplete freeze')
    for sub, expected, suffix in [('done', ids, '.json'), ('scored', fits, '.json'),
                                  ('scores', fits, '.csv')]:
        require({p.name for p in (old/sub).iterdir()} == {k+suffix for k in expected},
                'unexpected '+sub+' inventory')
    for key in sorted(ids):
        r = read(old/'done'/(key+'.json'))
        path = 'weights/'+key+'.pt'
        require(r['key'] == key and r['smoke'] is False and math.isfinite(r['val']) and
                digest(old/path) == r['sha256'], 'invalid fit '+key)
        r['path'] = path
        if key.startswith('fit.exposure.'):
            step = frozen[key]['shared_step']
            require(type(step) is int and 500 <= step <= min(r['steps'], 5000)
                    and step % 500 == 0, 'bad exposure step')
            r['path'] = f'state/{key}.{step}.pt'
            r.update(shared_step=step, sha256=digest(old/r['path']))
        require(r == frozen[key], 'freeze mismatch '+key)
        if key in fits:
            score = read(old/'scored'/(key+'.json'))
            require(score == dict(key=key, score=digest(old/'scores'/(key+'.csv'))),
                    'invalid score '+key)
    audit_report(old/'report', fits)


def evidence(a, progress, audit):
    old = a.previous
    expected = dict(stage='score', count=925, total=925, remaining=0, hosts=2,
                    active={}, failed={}, pending_inputs=[], input_errors={}, import_error=None,
                    waiting=False, draining=False, deferred=[], bridge_session=a.session)
    require(all(progress[k] == v for k,v in expected.items()), 'prior run incomplete or failed')
    require(not any((old/'failure').iterdir()) and not (old/'DRAIN').exists(), 'failure or drain')
    d = a.bridge/a.session
    for marker in ('stop', 'exited', 'accepted'):
        regular(d/marker)
    require(not (d/'fatal.json').exists() and read(d/'start.json') == a.audit, 'unclean bridge')
    lock = read(old/'stream_lock.json')
    require(lock['smoke'] == 0 and lock['manifest'] == MATRIX and not lock['deferred']
            and all(lock[k] == a.audit['spec'][k] for k in ('code','runtime','manifest')),
            'unrecognized stream')
    require(hashlib.sha256('\n'.join(lock['ids']).encode()).hexdigest() == ORDER, 'manifest IDs')
    pins = {t:digest(a.root/t/'provenance.json') for t in TASKS}
    require(all(regular(old/(t+'.pin')).read_text() == h for t,h in pins.items()), 'changed pins')
    require(read(old/'lock.json') == dict({k:v for k,v in lock.items() if k!='deferred'},
                                          inputs=pins), 'final lock mismatch')
    ids = set(lock['ids'])
    fits = {k for k in ids if k.startswith('fit.')}
    require(len(ids) == 1321 and len(fits) == 925, 'unexpected matrix')
    if audit:
        audit_artifacts(old, ids, fits)
    return {p:digest(old/p) for p in ('stream_progress.json', 'lock.json', 'freeze.json',
                                      'report/coverage.csv', 'report/summary.md')}


def gpu_idle():
    def query(fields):
        result = subprocess.run(['nvidia-smi', '--query-'+fields, '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=30, check=True)
        require(not result.stderr.strip(), 'nvidia-smi warning: '+result.stderr.strip())
        return result.stdout.strip()
    devices = []
    for line in query('gpu=uuid,name').splitlines():
        key, model = line.split(',', 1)
        require(re.fullmatch(r'GPU-[a-fA-F0-9-]{36}', key) and 'A800' in model,
                'unexpected GPU record')
        devices.append(key)
    require(len(devices) == len(set(devices)) == 4, 'expected four distinct A800 devices')
    require(not query('compute-apps=pid,gpu_uuid'), 'GPU compute process still present')
    return sorted(devices)


def blocked(a, stack):
    import fcntl
    # Never create or truncate a previous lock. Hold compatible read locks on
    # both waiters until both have handed off to the new process.
    for name in (a.bridge/'coordinator.lock', a.bridge/'worker.lock', a.previous/'coordinator.lock'):
        f = stack.enter_context(regular(name).open('rb'))
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return 'busy '+str(name)
    try:
        os.kill(a.pid, 0)
    except ProcessLookupError:
        return None
    if sys.platform.startswith('linux'):
        try:
            status = Path(f'/proc/{a.pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        except FileNotFoundError:
            return None
        if status == 'Z':
            return None
    return 'previous local PID '+str(a.pid)+' still exists'


def configure(a):
    require(not os.path.lexists(a.out), 'fresh output required')
    for name in ('previous','root','plan','bridge','out'):
        setattr(a, name, getattr(a, name).resolve())
    a.state = a.out.with_name('.'+a.out.name+'.handoff')
    for path in (a.out, a.state):
        for other in (a.previous, a.root, a.bridge, a.plan, SOURCE):
            require(path != other and path not in other.parents and other not in path.parents,
                    'overlapping output '+str(path))
    require(a.out.parent.is_dir() and not os.path.lexists(a.out), 'fresh output required')
    require(a.root.is_dir() and a.bridge.is_dir(), 'missing data or bridge')
    a.session = read(a.previous/'stream_progress.json')['bridge_session']
    require(re.fullmatch('[0-9a-f]{32}', a.session), 'bad session')
    a.audit = read(a.previous/('bridge-'+a.session+'.json'))
    spec = a.audit['spec']
    require(a.audit['session'] == a.session and spec['out'] == str(a.previous) and
            spec['root'] == str(a.root), 'wrong prior deployment')
    role = ('coordinator','worker')[a.node]
    local = a.audit[role]
    require(local['host'] == socket.gethostname(), 'wrong node for prior '+role)
    a.pid = local['pid']
    require(type(a.pid) is int and a.pid > 0, 'bad PID')
    a.lease = a.previous.parent/f'.response-{a.session}-{a.node}.lock'
    for protected in (a.previous,a.root,a.bridge,SOURCE):
        require(protected not in a.lease.parents, 'invalid lease parent')
    plan = read(a.plan)
    require(isinstance(plan, (dict,list)) and plan, 'invalid plan')


def deployment(a):
    regular(SOURCE/'run.py')
    code = {p.relative_to(SOURCE).as_posix():digest(p) for p in SOURCE.rglob('*.py')}
    return dict(plan=digest(a.plan), code=code, session=a.session, root=str(a.root),
                out=str(a.out), previous=str(a.previous), bridge=str(a.bridge),
                plan_path=str(a.plan), python=sys.version.split()[0])


def command(a):
    return [sys.executable, '-B', '-u', '-m', 'response.run', '--root', str(a.root),
            '--out', str(a.out), '--plan', str(a.plan), '--node', str(a.node),
            '--nodes', '2', '--gpus', '4']


def rendezvous(a, spec, proof, devices):
    state, me, peer = a.state, a.node, 1-a.node
    record = dict(node=me, token=uuid.uuid4().hex, host=socket.gethostname(),
                  pid=os.getpid(), devices=devices, spec=spec, proof=proof)
    publish(state/f'ready-{me}.json', record)
    deadline = time.monotonic()+a.timeout
    def receive(stage):
        path = state/f'{stage}-{peer}.json'
        while True:
            require(time.monotonic() < deadline, 'peer timeout')
            require(not (state/f'failed-{peer}.json').exists(), 'peer failed')
            if path.exists():
                return read(path)
            time.sleep(min(a.poll, 2))
    other = receive('ready')
    require(other['node'] == peer and other['host'] == a.audit[('coordinator','worker')[peer]]['host']
            and other['host'] != record['host'] and len(set(other['devices'])) == 4
            and not set(devices).intersection(other['devices']), 'wrong peer hardware')
    require(other['spec'] == spec and other['proof'] == proof, 'peer deployment or evidence mismatch')
    release = sorted([record, other], key=lambda r:r['node'])
    require(deployment(a) == spec and gpu_idle() == devices, 'local deployment changed')
    require(not os.path.lexists(a.out), 'output appeared before release')
    publish(state/f'release-{me}.json', release)
    require(receive('release') == release, 'inconsistent release')
    # flock can be host-local on a shared volume. Prove peer liveness
    # by requiring a fresh echo generated after seeing both release records.
    challenge = uuid.uuid4().hex
    publish(state/f'challenge-{me}.json', dict(token=challenge, release=release))
    question = receive('challenge')
    require(question['release']==release and re.fullmatch('[a-f0-9]{32}',question['token']),
            'wrong peer challenge')
    require(deployment(a)==spec and gpu_idle()==devices, 'deployment or device changed')
    publish(state/f'ack-{me}.json',dict(echo=question['token'],token=record['token']))
    require(receive('ack')==dict(echo=challenge,token=other['token']), 'invalid peer echo')
    return release


def wait(a, spec=None):
    last = None
    while True:
        p = read(a.previous/'stream_progress.json')
        require(p['bridge_session'] == a.session and not p['failed'] and not p['draining']
                and not (a.bridge/a.session/'fatal.json').exists(), 'prior session failed or changed')
        with ExitStack() as stack:
            reason = blocked(a, stack)
            if (not reason and (a.bridge/a.session/'stop').is_file()
                    and not (a.bridge/a.session/'exited').is_file()):
                reason = 'waiting for worker exit marker'
            if not reason:
                final = read(a.previous/'stream_progress.json')
                proof = evidence(a, final, a.check or a.node == 0)
                devices = gpu_idle()
                if a.check:
                    print('READY_LOCAL', proof, devices, flush=True)
                    return 0
                print('READY_LOCAL', a.node, devices, flush=True)
                release = rendezvous(a, spec, proof, devices)
                print('RELEASE', [r['token'] for r in release], flush=True)
                result = subprocess.run(command(a), cwd=SOURCE.parent)
                require(result.returncode == 0, 'response.run exit '+str(result.returncode))
                publish(a.state/f'finished-{a.node}.json', dict(at=time.time(), exit=0))
                return 0
        if reason != last or a.check:
            print('WAITING', reason, p['stage'], p['count'], '/', p['total'], flush=True)
            last = reason
        if a.check:
            return 0
        require(not (a.state/f'failed-{1-a.node}.json').exists(), 'peer failed')
        time.sleep(a.poll)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','previous','out','plan'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--bridge', type=Path)
    parser.add_argument('--node', choices=(0,1), type=int, required=True)
    parser.add_argument('--poll', type=float, default=15)
    parser.add_argument('--timeout', type=float, default=1800, help='peer handshake timeout in seconds')
    parser.add_argument('--check', action='store_true', help='read-only local status, never launch')
    a = parser.parse_args(argv)
    require(math.isfinite(a.poll) and a.poll > 0 and math.isfinite(a.timeout) and a.timeout > 0,
            'invalid timeouts')
    if a.bridge is None:
        a.bridge = a.previous.parent/'dual'
    configure(a)
    if a.check:
        return wait(a)
    import fcntl
    spec = deployment(a)
    # A lease per original pod prevents simultaneous releases to different
    # output paths. Per-output markers are single-use across all restarts.
    with ExitStack() as stack:
        fd = os.open(a.lease, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        lease = stack.enter_context(os.fdopen(fd, 'r+b'))
        require(os.fstat(fd).st_uid == os.getuid(), 'wrong lease owner')
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a.state.mkdir(mode=0o700, exist_ok=True)
        require(a.state.resolve() == a.state and a.state.stat().st_uid == os.getuid()
                and not a.state.stat().st_mode & 0o077, 'private state directory required')
        guard = stack.enter_context((a.state/f'waiter-{a.node}.lock').open('xb'))
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return wait(a, spec)
        except BaseException as e:
            publish(a.state/f'failed-{a.node}.json', dict(at=time.time(), reason=str(e)))
            raise


if __name__ == '__main__':
    sys.exit(main())
