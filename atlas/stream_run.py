"""Start a four-A800 Atlas run before all nine compiled datasets arrive.

python -u -m atlas.stream_run --root DATA --out NEW_OUT --lanes-per-gpu 3 --defer HX LDC

Omit --defer when no other workers own tasks. If deferring, atomically write
OUT/import_request.json as a JSON list of absolute stopped shard paths. Use []
to release all deferred tasks for retraining. Only deferred tasks may have
receipts in those shards. Leave the file in place. Create OUT/DRAIN to stop
dispatch after current jobs and remove it to resume with the same command.
Input directories must be atomically published and then kept immutable.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

from . import run
from .lanes import pin


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def event(out, kind, **info):
    record = dict(kind=kind, at=time.time(), **info)
    with (out/'events.jsonl').open('a', encoding='utf8') as f:
        print(json.dumps(record, allow_nan=False), file=f)
    print(kind, info, flush=True)


def verify_one(root, task):
    if task in ('Darcy', 'Transport'):
        from .twins import verify
    else:
        from .public import verify
    path = root/task
    before = run.digest(path/'provenance.json')
    verify(path)
    if before != run.digest(path/'provenance.json'):
        raise ValueError('input changed while verifying '+task)
    return before


class Inputs:
    """Verify new tasks off the dispatch thread. Pinned data must reverify on resume."""
    def __init__(self, root, out, tasks, executor):
        self.root, self.out, self.tasks, self.executor = root, out, tasks, executor
        self.pins, self.errors, self.checking = {}, {}, {}
        self.retry = {}
        for task in tasks:
            p = out/(task+'.pin')
            if p.exists():
                h = verify_one(root, task)
                if h != p.read_text():
                    raise ValueError('pinned data changed '+task)
                self.pins[task] = h

    def poll(self):
        for task, future in list(self.checking.items()):
            if not future.done():
                continue
            del self.checking[task]
            try:
                h = future.result()
            except Exception as exc:
                self.errors[task] = str(exc)
                self.retry[task] = time.monotonic()+120
                event(self.out, 'invalid input', task=task, error=str(exc))
                continue
            path = self.out/(task+'.pin')
            tmp = path.with_suffix('.tmp')
            tmp.write_text(h)
            tmp.replace(path)
            self.pins[task] = h
            self.errors.pop(task, None)
            event(self.out, 'verified', task=task, sha256=h)
        for task in self.tasks:
            if task in self.pins or task in self.checking or self.retry.get(task, 0)>time.monotonic():
                continue
            if (self.root/task/'provenance.json').is_file():
                self.checking[task] = self.executor.submit(verify_one, self.root, task)


def restore(rows, out, score=False):
    directory = out/('scored' if score else 'done')
    ids = {r['id'] for r in rows if not score or r['stage']!='tune'}
    done = {p.stem for p in directory.glob('*.json')}
    if not done <= ids:
        raise ValueError('foreign receipts')
    for key in done:
        d = read(directory/(key+'.json'))
        if d['key'] != key:
            raise ValueError('wrong receipt '+key)
        if score:
            if run.digest(out/'scores'/(key+'.csv')) != d['score']:
                raise ValueError('changed score '+key)
        elif d['smoke'] or run.digest(out/'weights'/(key+'.pt')) != d['sha256']:
            raise ValueError('changed or diagnostic fit '+key)
    if not score:
        for row in rows:
            if row['id'] in done and not dependencies(row) <= done:
                raise ValueError('missing dependency of '+row['id'])
    return done


def imports(out, defer, rows, hashes, lock, gpu):
    from .merge import import_shards
    from .train import write
    pin(out/'lock.json', dict(lock, inputs=hashes), write)
    marker = out/'imported.json'
    if marker.exists():
        paths = []
    elif defer:
        request = out/'import_request.json'
        if not request.is_file():
            return False
        names = read(request)
        if not isinstance(names, list) or any(not isinstance(s,str) or not Path(s).is_absolute() for s in names):
            raise ValueError('expected a JSON array of absolute shard paths')
        paths = [Path(s) for s in names]
        allowed = {r['id'] for r in rows if r['task'] in defer}
        for path in paths:
            supplied = {p.stem for p in (path/'done').glob('*.json')}
            if not supplied <= allowed:
                raise ValueError('source includes tasks outside --defer')
    else:
        paths = []
    # stream_progress.json is distinct from the final coordinator progress.
    # Deferred IDs cannot be dispatched until this transaction has committed.
    import_shards(paths, out, rows, hashes, gpu)
    ledger = out/'imports.json'
    pin(marker, dict(ledger=run.digest(ledger) if ledger.exists() else None), write)
    return True


def dependencies(row):
    return set(filter(None, row['depends_on'].split('|')))


def ready(row, done, verified, deferred):
    from .episodes import domains
    return (row['task'] not in deferred and dependencies(row) <= done
            and set(domains(row)) <= verified)


def _init(rank, fd, threads):
    global _guard, _previous
    _guard = fd.detach()
    _previous = None
    run.init_worker(rank, threads)


def _job(row, root, out, score):
    global _previous
    from . import train
    import torch
    if _previous != row['task']:
        train.cached.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        _previous = row['task']
    return run.worker(row, root, out, score, 0)


def pool_for(guard, rank, threads):
    from multiprocessing.reduction import DupFd
    return ProcessPoolExecutor(1, mp_context=mp.get_context('spawn'), initializer=_init,
                               initargs=(rank, DupFd(guard.fileno()), threads))


def dispatch(args, rows, lock, guard, data, score=False):
    """One active row per lane. Isolate failures and continue independent rows."""
    from .train import write
    out = args.out
    if score and not (out/'freeze.json').is_file():
        raise ValueError('scoring before freeze')
    phase = 'score' if score else 'fit'
    ranks = run.worker_ranks(1 if score else args.lanes_per_gpu)
    threads = 1 if len(ranks)>4 else 2
    pools = {}
    free = list(reversed(range(len(ranks))))
    running, failed = {}, {}
    pending = [r for r in rows if not score or r['stage']!='tune']
    total = len(pending)
    pending.sort(key=lambda r: (-int(r['cap_A800_min'])*(3 if r['stage']=='tune' else 1),
                                 r['model']!='QPE', r['task'], r['model']))
    done = restore(rows, out, score)
    if not score:
        from .episodes import domains
        for r in rows:
            if r['id'] in done and not set(domains(r)) <= data.pins.keys():
                raise ValueError('receipt without verified inputs '+r['id'])
    pending = [r for r in pending if r['id'] not in done]
    imported = score
    deferred = set(args.defer) if not score else set()
    idle_since = None
    retry_import = 0
    import_error = None
    try:
        while True:
            pause = (out/'DRAIN').exists()
            if not imported and not pause:
                data.poll()
                if len(data.pins)==len(data.tasks) and time.monotonic()>=retry_import:
                    try:
                        imported = imports(out, deferred, rows, data.pins, lock, lock['runtime']['gpu'][0])
                    except (OSError, ValueError, KeyError) as exc:
                        import_error = str(exc)
                        event(out, 'import failure', error=import_error)
                        retry_import = time.monotonic()+120
                    if imported:
                        import_error = None
                        # Only deferred rows could be added. Local fits may
                        # finish while copying and are consumed via futures.
                        if deferred:
                            added = restore(rows, out)
                            done.update(r['id'] for r in rows if r['task'] in deferred and r['id'] in added)
                            pending = [r for r in pending if r['id'] not in done]
                        deferred.clear()
                        event(out, 'inputs committed', done=len(done))
            if not pause:
                for row in pending.copy():
                    if not free:
                        break
                    if not score and not ready(row, done, data.pins.keys(), deferred):
                        continue
                    lane = free.pop()
                    if lane not in pools:
                        pools[lane] = pool_for(guard, ranks[lane], threads)
                    future = pools[lane].submit(_job, row, args.root, out, score)
                    running[future] = lane, row
                    pending.remove(row)
                    event(out, 'submit', phase=phase, id=row['id'], lane=lane, gpu=ranks[lane])
            progress = dict(stage=phase, count=len(done), total=total, at=time.time(),
                            remaining=total-len(done), active={r['id']:lane for lane,r in running.values()},
                            failed=failed, deferred=sorted(deferred), import_error=import_error,
                            pending_inputs=sorted(set(data.tasks)-data.pins.keys()), input_errors=data.errors,
                            draining=pause, lanes_per_gpu=len(ranks)//4, waiting=not running and len(done)<total)
            write(progress, out/'stream_progress.json')
            if not running:
                if pause:
                    return 75
                if imported:
                    if len(done)==total:
                        return 0
                    event(out, 'blocked', failed=list(failed), pending=[r['id'] for r in pending])
                    return 1
                if idle_since is None:
                    idle_since = time.monotonic()
                if args.idle_minutes and time.monotonic()-idle_since >= 60*args.idle_minutes:
                    return 75
                time.sleep(args.poll_seconds)
                continue
            idle_since = None
            for future in wait(running, timeout=args.poll_seconds, return_when=FIRST_COMPLETED).done:
                lane, row = running.pop(future)
                key = row['id']
                free.append(lane)
                try:
                    result = future.result()
                    if result['key']!=key:
                        raise ValueError('unexpected worker receipt')
                except Exception as exc:
                    traceback.print_exc()
                    failed[key] = str(exc)
                    detail = dict(id=key, phase=phase, error=str(exc), traceback=traceback.format_exc())
                    write(detail, out/'failure'/(key+'.json'))
                    event(out, 'failed', phase=phase, id=key, lane=lane, error=str(exc))
                    pools.pop(lane).shutdown(wait=True)
                    continue
                done.add(key)
                event(out, 'completed', phase=phase, id=key, lane=lane, count=len(done))
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True)


def launch(args, guard):
    import torch
    from .episodes import TASKS
    from .train import write
    rows = run.manifest()
    out = args.out
    if torch.cuda.device_count()!=4 or any('A800' not in torch.cuda.get_device_name(i) for i in range(4)):
        raise RuntimeError('requires four allocated A800 devices')
    runtime = dict(gpu=[torch.cuda.get_device_name(i) for i in range(4)],
                   torch=str(torch.__version__), cuda=torch.version.cuda, lanes_per_gpu=args.lanes_per_gpu)
    lock = dict(manifest=run.digest(run.MATRIX), smoke=0, runtime=runtime,
                code={str(p.relative_to(run.HERE.parent)):run.digest(p) for p in
                      [*run.HERE.rglob('*.py'), *(run.HERE.parent/'zero423').rglob('*.py')]},
                ids=[r['id'] for r in rows])
    if not (out/'stream_lock.json').exists() and any(
            p.name not in ('coordinator.lock','import_request.json') for p in out.iterdir()):
        raise ValueError('fresh output directory required')
    pin(out/'stream_lock.json', dict(lock, deferred=sorted(set(args.defer))), write)
    for d in ('state','done','weights','scores','scored','failure'):
        (out/d).mkdir(exist_ok=True)
    with ThreadPoolExecutor(1) as executor:
        data = Inputs(args.root, out, TASKS, executor)
        if (out/'freeze.json').exists():
            if len(restore(rows,out))!=len(rows) or set(data.pins)!=set(TASKS):
                raise ValueError('incomplete frozen run')
        status = dispatch(args, rows, lock, guard, data)
        if status:
            return status
        if run.preflight(args.root) != data.pins:
            raise ValueError('changed data before freeze')
        run.freeze(rows, out)
        status = dispatch(args, rows, lock, guard, data, score=True)
        if status:
            return status
    from .report import generate
    generate(out, run.MATRIX, False, figures=True)
    return 0


def main():
    import fcntl
    from .episodes import TASKS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--defer', nargs='*', choices=TASKS, default=[])
    p.add_argument('--lanes-per-gpu', type=int, choices=range(1,9), default=1)
    p.add_argument('--poll-seconds', type=float, default=10)
    p.add_argument('--idle-minutes', type=float, default=1440)
    args = p.parse_args()
    if args.poll_seconds<=0 or args.idle_minutes<0:
        p.error('positive polling interval and nonnegative idle timeout required')
    args.root, args.out = args.root.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'
    with (args.out/'coordinator.lock').open('a+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
        return launch(args, guard)


if __name__ == '__main__':
    sys.exit(main())
