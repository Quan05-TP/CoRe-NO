"""Concurrent Linux pre-freeze workers for a single visible GPU.

Use a fresh output directory per runtime and lane count. Touch OUT/DRAIN to
finish running jobs without claiming new ones. Remove DRAIN before resuming.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import traceback

from . import run


def _init(lock):
    # Retain the same flock even if the coordinator is killed during a fit.
    global _guard, _domain
    _guard = lock.detach()
    _domain = None
    import torch
    run.init_worker(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _fit(row, root, out):
    global _domain
    import gc
    import torch
    from . import train
    if _domain != row['task']:
        train.cached.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        _domain = row['task']
    print('START', row['id'], os.getpid(), time.time(), flush=True)
    return train.fit(row, root, out, run.DEVICE)


def choose(rows, done, busy, failed, available):
    for row in rows:
        key = row['id']
        if key in done or key in busy or key in failed:
            continue
        if any(d and d not in done for d in row['depends_on'].split('|')):
            continue
        if available(row['task']):
            return row
    return None


def pin(path, stamp, write):
    if path.exists():
        if json.loads(path.read_text()) != stamp:
            raise ValueError('changed run stamp ' + path.name)
    else:
        write(stamp, path)


def work(a, guard):
    import torch
    from .shard import inputs, training_hash
    from .train import write
    from multiprocessing.reduction import DupFd
    if torch.cuda.device_count() != 1:
        raise RuntimeError('assign exactly one visible GPU per shard')
    out = a.out
    rows = [r for r in run.manifest() if r['task'] in a.tasks]
    rows.sort(key=lambda r: (a.tasks.index(r['task']), r['stage'] != 'tune',
                             r['track'] != 'single', r['model'] != 'QPE'))
    stamp = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                 python=platform.python_version(), cuda=torch.version.cuda,
                 matrix=run.digest(run.MATRIX), code=training_hash(), tasks=a.tasks)
    config = dict(lanes=a.lanes, threads=1, scheduler=run.digest(Path(__file__)), **stamp)
    if not (out/'lanes.json').exists() and any(p.name != 'coordinator.lock' for p in out.iterdir()):
        raise ValueError('use a new directory for parallel training')
    pin(out/'lanes.json', config, write)
    pin(out/'shard.json', stamp, write)
    for d in ['state','done','weights','scored','scores','failure']:
        (out/d).mkdir(exist_ok=True)
    print('GPU', stamp['gpu'], 'lanes', a.lanes, 'fits', len(rows), flush=True)
    ready, done, failed = set(), set(), set()

    def available(task):
        if task not in ready:
            path = out/(task+'.pin')
            if not (a.root/task/'provenance.json').is_file():
                if path.exists():
                    raise ValueError('missing pinned input ' + task)
                return False
            h = inputs(a.root, task)
            if path.exists() and path.read_text() != h:
                raise ValueError('changed input ' + task)
            if not path.exists():
                tmp = path.with_suffix('.tmp')
                tmp.write_text(h)
                tmp.replace(path)
            ready.add(task)
        return True

    for row in rows:
        key = row['id']
        receipt = out/'done'/(key+'.json')
        if receipt.exists():
            rec = json.loads(receipt.read_text())
            if (rec['smoke'] or rec['key'] != key or
                    run.digest(out/'weights'/(key+'.pt')) != rec['sha256'] or
                    not (out/(row['task']+'.pin')).exists() or not available(row['task'])):
                raise ValueError('invalid receipt ' + key)
            done.add(key)
    if {x.stem for x in (out/'done').glob('*.json')} != done:
        raise ValueError('foreign receipts')
    pools = [ProcessPoolExecutor(1, mp_context=mp.get_context('spawn'), initializer=_init,
                                 initargs=(DupFd(guard.fileno()),)) for _ in range(a.lanes)]
    free = list(range(a.lanes))
    running, active = {}, {}
    idle = None

    def event(key, lane, kind):
        with (out/'events.jsonl').open('a') as f:
            print(json.dumps(dict(id=key, lane=lane, kind=kind, at=time.time(),
                                  active=len(active), lanes=a.lanes)), file=f)

    try:
        while True:
            drain = (out/'DRAIN').exists() or len(failed) >= 3
            while free and not drain:
                row = choose(rows, done, active, failed, available)
                if not row:
                    break
                lane = free.pop()
                key = row['id']
                future = pools[lane].submit(_fit, row, a.root, out)
                running[future] = key, lane
                active[key] = dict(lane=lane, start=time.time())
                event(key, lane, 'submit')
            write(dict(done=len(done), total=len(rows), active=active, lanes=a.lanes,
                       waiting=not running and len(done)<len(rows), draining=drain,
                       failed=sorted(failed), at=time.time()), out/'progress.json')
            if not running:
                if failed:
                    return 1
                if drain or len(done) == len(rows):
                    return 0
                if idle is None:
                    idle = time.monotonic()
                if time.monotonic()-idle >= a.idle_minutes*60:
                    return 75
                time.sleep(20)
                continue
            idle = None
            for future in wait(running, timeout=20, return_when=FIRST_COMPLETED).done:
                key, lane = running.pop(future)
                del active[key]
                free.append(lane)
                try:
                    result = future.result()
                except Exception as exc:
                    traceback.print_exc()
                    failed.add(key)
                    event(key, lane, 'error')
                    write(dict(id=key, error=str(exc)), out/'failure'/(key+'.json'))
                    if isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError, BrokenProcessPool)):
                        raise
                    continue
                done.add(key)
                event(key, lane, 'done')
                print('DONE', len(done), result, flush=True)
    finally:
        for pool in pools:
            pool.shutdown(wait=True)


def main():
    import fcntl
    for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[env] = '1'
    from .episodes import TASKS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tasks', nargs='+', choices=TASKS, required=True)
    p.add_argument('--lanes', type=int, required=True)
    p.add_argument('--idle-minutes', type=float, default=1440)
    a = p.parse_args()
    if a.lanes < 1 or a.idle_minutes < 0 or len(set(a.tasks)) != len(a.tasks):
        p.error('positive lanes, nonnegative idle timeout and distinct tasks required')
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out/'coordinator.lock').open('a+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return work(a, guard)


if __name__ == '__main__':
    sys.exit(main())
