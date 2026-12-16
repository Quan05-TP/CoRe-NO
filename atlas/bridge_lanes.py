"""Two-node launcher. Deploy this file OUTSIDE both immutable source packages.

Both nodes share absolute GPFS paths and PYTHONPATH. Use a dedicated bridge.
GPU06: python -u bridge_lanes.py worker --bridge dual --root data --out run_stable --lanes-per-gpu 5
GPU05: python -u bridge_lanes.py coordinator --bridge dual -- [atlas.recover_stream arguments]
Resume with new worker and: python -u bridge_lanes.py resume --bridge dual -- [atlas.stream_run arguments]

Only the coordinator dispatches jobs and decides the freeze. A worker receives
manifest IDs, never executable code. Keep both processes alive until completion.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import traceback
import uuid

from atlas import run, stream_run as stream


def check(ok, message):
    if not ok:
        raise RuntimeError('bridge: '+message)


def put(path, value):
    tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def get(path):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except FileNotFoundError:
        return None


@contextmanager
def exclusive(path):
    import fcntl
    with path.open('a+b') as f:
        fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield f


@contextmanager
def pulse(path):
    stop = threading.Event()
    path.touch()
    def heart():
        while not stop.wait(5):
            path.touch()
    t = threading.Thread(target=heart, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()


def fresh(path, age=180):
    try:
        return abs(time.time()-path.stat().st_mtime)<age
    except FileNotFoundError:
        return False


def stamp(root, out, lanes):
    from atlas import recover_stream as recovery
    return dict(root=str(root.resolve()),out=str(out.resolve()),runtime=recovery.runtime(lanes),
                code=recovery.inventory(run.HERE.parent),manifest=run.digest(run.MATRIX),
                bridge_sha=run.digest(Path(__file__)))


def device():
    import torch
    return dict(host=socket.gethostname(),pid=os.getpid(),
                devices=[dict(index=i, model=torch.cuda.get_device_name(i),
                              bytes=torch.cuda.get_device_properties(i).total_memory,
                              uuid=str(getattr(torch.cuda.get_device_properties(i),'uuid','')))
                         for i in range(4)])


def validate_job(job, rows, root, out, lanes):
    from atlas.episodes import domains
    key, lane, phase = job['id'], job['lane'], job['phase']
    check(phase in ('fit','score') and type(lane) is int and
          0<=lane<(4 if phase=='score' else 4*lanes),'invalid phase or lane')
    row = rows[key]
    score = phase=='score'
    check(score==(out/'freeze.json').is_file(),'freeze barrier')
    if score:
        check(row['stage']=='fit' and (out/'done'/(key+'.json')).is_file(),'invalid scoring row')
    else:
        check(all((out/'done'/(k+'.json')).is_file() for k in stream.dependencies(row)),
              'unsatisfied dependency')
    for task in domains(row, testing=score):
        check((out/(task+'.pin')).read_text()==run.digest(root/task/'provenance.json'),
              'unverified input '+task)
    folder = 'scored' if score else 'done'
    check(not (out/folder/(key+'.json')).exists(),'duplicate '+key)
    return row


def verify_result(out, job, result):
    key = job['id']
    score = job['phase']=='score'
    path = out/('scored' if score else 'done')/(key+'.json')
    artifact = out/('scores' if score else 'weights')/(key+('.csv' if score else '.pt'))
    check(result['key']==key and get(path)==result,'wrong receipt '+key)
    check(run.digest(artifact)==result['score' if score else 'sha256'],'changed artifact '+key)
    if not score:
        check(result.get('smoke') is False,'diagnostic '+key)
    return result


def process_jobs(session, guard, root, out, lanes):
    rows = {r['id']:r for r in run.manifest()}
    pools, running, seen = {}, {}, set()
    phase = 'fit'
    def release():
        for pool in pools.values():
            pool.shutdown(wait=True)
        pools.clear()
    try:
        while True:
            if (session/'stop').exists() and not running:
                return
            check(fresh(session/'coordinator.heartbeat'),'coordinator heartbeat expired')
            for lane,(job,f) in list(running.items()):
                if not f.done():
                    continue
                del running[lane]
                try:
                    response = dict(result=f.result())
                except Exception:
                    response = dict(error=traceback.format_exc()[-12000:])
                    pools.pop(lane).shutdown(wait=True)
                put(session/('reply-'+job['ticket']+'.json'),response)
                print('reply',job['id'],lane,'error' if 'error' in response else 'done',flush=True)
            for path in sorted(session.glob('lane-*.json')):
                job = get(path)
                if not job or job['ticket'] in seen:
                    continue
                lane = job['lane']
                check(path.name==f'lane-{lane}.json' and lane not in running,'busy lane')
                check(uuid.UUID(hex=job['ticket']).hex==job['ticket'],'ticket')
                check(job['id'] not in {j['id'] for j,_ in running.values()},'duplicate in flight')
                row = validate_job(job,rows,root,out,lanes)
                if job['phase']!=phase:
                    check(not running and phase=='fit','phase overlap')
                    release()
                    phase = 'score'
                if lane not in pools:
                    pools[lane] = stream.pool_for(guard,lane%4,2 if phase=='score' or lanes==1 else 1)
                f = pools[lane].submit(stream._job,row,root,out,phase=='score')
                seen.add(job['ticket'])
                running[lane] = job,f
                print('submit',job['id'],lane,'gpu',lane%4,flush=True)
            time.sleep(1)
    finally:
        release()


def worker(args):
    bridge = args.bridge
    root, out = args.root.resolve(), args.out.resolve()
    with exclusive(bridge/'worker.lock') as guard:
        worker_id = uuid.uuid4().hex
        session = bridge/worker_id
        session.mkdir()
        try:
            spec = stamp(root,out,args.lanes_per_gpu)
            hello = dict(id=worker_id, spec=spec, worker=device())
            with pulse(session/'worker.heartbeat'):
                put(bridge/'worker.json',hello)
                print('READY',worker_id,hello['worker'],flush=True)
                while not (session/'start.json').is_file():
                    if (session/'stop').exists():
                        return 0
                    time.sleep(2)
                check(get(session/'start.json')['spec']==spec,'coordinator source or runtime mismatch')
                lock = get(out/'stream_lock.json')
                check(lock and all(lock[k]==spec[k] for k in ('code','manifest','runtime')),
                      'bad stream lock')
                (session/'accepted').touch()
                process_jobs(session,guard,root,out,args.lanes_per_gpu)
        except BaseException:
            put(session/'fatal.json',dict(error=traceback.format_exc()[-12000:]))
            raise
        finally:
            (session/'exited').touch()
    return 0


def remote_alive(session):
    fatal = get(session/'fatal.json')
    if fatal:
        raise RuntimeError(fatal['error'])
    check(not (session/'exited').exists() and fresh(session/'worker.heartbeat'),'worker lost')


class RemotePool:
    def __init__(self, session, lane, phase):
        self.session, self.lane, self.phase = session,lane,phase
        self.executor = ThreadPoolExecutor(1)

    def submit(self, fn, row, root, out, score):
        remote_alive(self.session)
        check(score==(self.phase=='score') and fn is stream._job,'unsupported remote call')
        job = dict(ticket=uuid.uuid4().hex, id=row['id'], lane=self.lane, phase=self.phase)
        put(self.session/f'lane-{self.lane}.json',job)
        def receive():
            reply = self.session/('reply-'+job['ticket']+'.json')
            while True:
                data = get(reply)
                if data is not None:
                    if 'error' in data:
                        raise RuntimeError(data['error'])
                    return verify_result(out,job,data['result'])
                remote_alive(self.session)
                time.sleep(1)
        return self.executor.submit(receive)

    def shutdown(self, wait=True):
        self.executor.shutdown(wait=wait)


def connect(bridge, args):
    spec = stamp(args.root,args.out,args.lanes_per_gpu)
    owner = device()
    print('Waiting for second four-GPU host',flush=True)
    while True:
        hello = get(bridge/'worker.json')
        if hello:
            key = hello['id']
            check(uuid.UUID(hex=key).hex==key,'session name')
            session = bridge/key
            if (fresh(session/'worker.heartbeat',30) and not (session/'start.json').exists()
                    and not (session/'exited').exists() and not (session/'stop').exists()):
                check(hello['spec']==spec,'worker deployment mismatch')
                peer = hello['worker']
                check(owner['host']!=peer['host'],'same host')
                ids = [{d['uuid'] for d in x['devices'] if d['uuid']} for x in (owner,peer)]
                check(not ids[0]&ids[1],'GPU assigned twice')
                return session,dict(session=key,spec=spec,coordinator=owner,worker=peer,at=time.time())
        time.sleep(2)


def patched_dispatch(session, original, args, rows, lock, guard, data, score=False):
    from atlas import train
    original_pool, original_ranks, original_write = stream.pool_for, run.worker_ranks, train.write
    lanes = 1 if score else args.lanes_per_gpu
    local = original_ranks(lanes)
    expanded = local+list(range(4,4+len(local)))
    def pool(fd, rank, threads):
        if rank<4:
            return original_pool(fd,rank,2 if lanes==1 else 1)
        return RemotePool(session,rank-4,'score' if score else 'fit')
    def write(obj,path):
        if path.name=='stream_progress.json':
            remote_alive(session)
            obj.update(lanes_per_gpu=lanes,hosts=2,bridge_session=session.name,
                       lanes_per_host=len(local))
        original_write(obj,path)
    try:
        stream.pool_for, run.worker_ranks, train.write = pool,lambda n:expanded,write
        return original(args,rows,lock,guard,data,score)
    finally:
        stream.pool_for, run.worker_ranks, train.write = original_pool,original_ranks,original_write


def coordinator(bridge, argv, resume):
    from atlas import recover_stream as recovery
    original_launch, original_dispatch = stream.launch, stream.dispatch
    def launch(args,guard):
        session, audit = connect(bridge,args)
        with pulse(session/'coordinator.heartbeat'):
            try:
                put(session/'start.json',audit)
                while not (session/'accepted').exists():
                    remote_alive(session)
                    time.sleep(1)
                put(args.out/('bridge-'+session.name+'.json'),audit)
                print('CONNECTED',session.name,audit['worker'],flush=True)
                stream.dispatch = lambda *a,**kw: patched_dispatch(session,original_dispatch,*a,**kw)
                return original_launch(args,guard)
            finally:
                stream.dispatch = original_dispatch
                (session/'stop').touch()
    with exclusive(bridge/'coordinator.lock'):
        original_argv=sys.argv
        try:
            stream.launch = launch
            sys.argv = [original_argv[0],*argv]
            return stream.main() if resume else recovery.main()
        finally:
            stream.launch,sys.argv = original_launch,original_argv


def main():
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k]='1'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=['worker','coordinator','resume'])
    p.add_argument('--bridge',type=Path,required=True)
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--lanes-per-gpu',type=int,default=5,choices=range(1,9))
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    args = p.parse_args(argv[:cut])
    args.bridge = args.bridge.resolve()
    args.bridge.mkdir(parents=True,exist_ok=True)
    if args.role=='worker':
        if not args.root or not args.out:
            p.error('worker needs --root and --out')
        return worker(args)
    if not argv[cut+1:]:
        p.error('supply coordinator arguments after --')
    return coordinator(args.bridge,argv[cut+1:],args.role=='resume')


if __name__=='__main__':
    sys.exit(main())
