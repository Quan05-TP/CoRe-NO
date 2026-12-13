"""Train a fixed matrix as complete data views arrive, with one shared test gate.

    python -u -B zero423/rolling.py all --data DATA --out OUT --generate-ch

Publish DATA/<task> atomically, or transfer provenance.json last. No changes
to a published task are allowed. Use the identical command to resume. Monitor
OUT/rolling.json and OUT/pilot.csv. Exit 75 means the configured time limit
was reached. No idle timeout applies by default. Only --demo accepts subsets.
"""
import argparse
import contextlib
import csv
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
import math
import multiprocessing as mp
import os
import sys
import time
import traceback

import run
from engine import XC, atomic, digest, dump, load, require
import torch


def parse():
    extra = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra.add_argument('--poll-seconds', type=float, default=15.)
    extra.add_argument('--idle-minutes', type=float, default=0.)
    extra.add_argument('--cpu-workers', type=int, default=1, help='Local CPU rehearsal only')
    if '--help' in sys.argv or '-h' in sys.argv:
        print(__doc__)
        extra.print_help()
    opts, rest = extra.parse_known_args()
    saved = sys.argv
    try:
        sys.argv = [saved[0], *rest]
        a = run.cli()
    finally:
        sys.argv = saved
    require(a.action in ('all', 'train', 'score'), 'choose all, train or score')
    require(a.demo or (a.stage == 'full' and not any((a.tasks, a.methods, a.seeds))),
            'production requires all 423 fits in one experiment')
    require(opts.cpu_workers >= 1 and (opts.cpu_workers == 1 or a.devices == 'cpu'),
            '--cpu-workers is only for CPU devices')
    require(math.isfinite(opts.poll_seconds) and opts.poll_seconds > 0 and
            math.isfinite(opts.idle_minutes) and opts.idle_minutes >= 0 and
            math.isfinite(a.max_hours) and a.max_hours >= 0, 'invalid time limit')
    return a, opts


def needs(row):
    return {*XC, 'RD'} if row['task'] == 'XC' else {row['task']}


def signature(a, rows):
    ignored = {'data', 'out', 'action', 'devices', 'max_hours', 'generate_ch'}
    config = {k: v for k, v in vars(a).items() if k not in ignored}
    scripts = [*run.CODE, 'rolling.py', 'cht/generate.py', 'cht/physics.py', 'other_data.py']
    return dict(runs=[r['run'] for r in rows], config=config, smoke=False,
                code={k: digest(run.HERE / k) for k in scripts})


def open_manifest(a, rows):
    path = a.out / 'manifest.json'
    key = signature(a, rows)
    if path.is_file():
        previous = load(path)
        pins = previous.pop('data')
        require(previous == key, 'changed code, matrix or fit settings, use another --out')
        require(set(pins) <= set().union(*(needs(r) for r in rows)), 'unknown input pin')
        return pins
    require(not any(p.name != '.lock' for p in a.out.iterdir()), 'nonempty experiment directory')
    dump(path, dict(**key, data={}))
    return {}


def accepted(a, task):
    path = a.data / task / 'provenance.json'
    before = digest(path)
    pin = run.inspect_data(a.data, task, False, a.demo)
    require(pin == before, 'manifest changed during verification')
    return pin


def receipt(a, row):
    rec = run.valid_fit(a.out / row['run'])
    require((rec['run'], rec['seed']) == (row['run'], row['seed']), 'wrong receipt')
    require(row['method'] == 'XGB' or rec['history'][-1]['step'] == a.steps,
            'incomplete fit receipt')
    return rec


def pilot(a, rows, done):
    selected = [r for r in rows if r['order'] == 'dev' and r['run'] in done]
    if not selected:
        return
    timings = {r['run']: receipt(a, r)['seconds'] for r in selected}
    def write(path):
        with path.open('w', encoding='utf8', newline='') as fp:
            w = csv.writer(fp)
            w.writerow(['task', 'method', 'minutes'])
            for r in selected:
                w.writerow([r['task'], r['method'], timings[r['run']] / 60])
    atomic(a.out / 'pilot.csv', write)
    dump(a.out / 'pilot.json', timings)


def init_lane(device):
    torch.set_num_threads(1)
    if device.startswith('cuda:'):
        pos = int(device.split(':')[1])
        env = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = env.split(',')[pos] if env else str(pos)
        torch.cuda.set_device(0)


def fit_one(a, row, lane):
    device = torch.device('cuda:0' if lane.startswith('cuda:') else 'cpu')
    if row is None:
        from cht.generate import run as generate
        generate(a.data, device.type, smoke=a.demo)
    else:
        run.one(row, a, device, 'fit')
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def next_row(rows, cpu, ready, done, busy, failed, no_tune):
    # Select learning rates with the first planned seed regardless of lane count.
    first = {}
    for row in rows:
        if (row['device'] == 'cpu') != cpu:
            continue
        name = row['run']
        recipe = row['task'], row['method']
        leader = first.setdefault(recipe, name)
        if name in done:
            continue
        if not cpu and not no_tune and leader != name and leader not in done:
            continue
        if name not in busy and name not in failed and needs(row) <= ready:
            return row
    return None


def train(a, opts, rows, devices, pins, deadline):
    # An absent dataset delays its own rows only. Do not enter a stage barrier.
    tasks = list(dict.fromkeys(t for r in rows for t in sorted(needs(r))))
    done, failed, ready = set(), {}, set()
    for r in rows:
        folder = a.out / r['run']
        require(not (folder / 'scores.json').exists(), 'scores exist without a global freeze')
        if folder.exists():
            require(needs(r) <= pins.keys(), 'unbound training directory')
        if (folder / 'fit.json').exists():
            receipt(a, r)
            done.add(r['run'])
    pilot(a, rows, done)
    key = signature(a, rows)
    checking, active, errors, retry = {}, {}, {}, {}
    idle_since = None
    previous = None

    def status(state):
        nonlocal previous
        info = dict(state=state, fits=len(done), total=len(rows), verified=sorted(ready),
                    waiting=sorted(set(tasks)-ready), checking=sorted(checking),
                    running={k: v[0] for k, v in active.items()}, failed=dict(failed),
                    input_errors=dict(errors))
        if info != previous:
            dump(a.out / 'rolling.json', dict(**info, updated=time.time()))
            print(f"{state} {len(done)}/{len(rows)} running={info['running']} waiting={info['waiting']}",
                  flush=True)
            previous = info

    with contextlib.ExitStack() as stack:
        def pool(lane):
            return stack.enter_context(ProcessPoolExecutor(max_workers=1,
                mp_context=mp.get_context('spawn'), initializer=init_lane, initargs=(lane,)))
        lanes = {lane: pool(lane) for lane in devices}
        # XGBoost runs inside its own child executable, never importing it into PyTorch.
        if any(r['device'] == 'cpu' for r in rows):
            lanes['tree'] = stack.enter_context(ThreadPoolExecutor(1))
        hasher = stack.enter_context(ThreadPoolExecutor(1))
        if ('CH' in tasks and a.generate_ch and 'CH' not in pins and
                not (a.data / 'CH').exists() and time.time() < deadline):
            require(a.devices != 'cpu' or a.demo, 'CH production requires CUDA')
            lane = devices[-1]
            active[lane] = ('generate-CH', lanes[lane].submit(fit_one, a, None, lane))
        while True:
            now = time.time()
            for lane, (name, future) in list(active.items()):
                if not future.done():
                    continue
                del active[lane]
                try:
                    future.result()
                    if name != 'generate-CH':
                        r = next(r for r in rows if r['run'] == name)
                        rec = receipt(a, r)
                        done.add(name)
                        print(f"fit {name} {lane} {rec['seconds']:.2f}s", flush=True)
                        if r['order'] == 'dev':
                            pilot(a, rows, done)
                except Exception as exc:
                    failed[name] = str(exc)
                    dump(a.out / ('error-' + name + '.json'),
                         dict(phase='fit', error=traceback.format_exc()))
                    print('failed', name, str(exc), flush=True)
            for task, future in list(checking.items()):
                if not future.done():
                    continue
                del checking[task]
                try:
                    pin = future.result()
                except Exception as exc:
                    if task in pins:
                        raise ValueError('pinned input no longer valid ' + task) from exc
                    errors[task] = str(exc)
                    print('waiting for valid input', task, str(exc), flush=True)
                    retry[task] = now + opts.poll_seconds
                    continue
                require(pins.get(task, pin) == pin, 'data changed for ' + task)
                if task not in pins:
                    pins[task] = pin
                    dump(a.out / 'manifest.json', dict(**key, data=pins))
                ready.add(task)
                errors.pop(task, None)

            if now >= deadline:
                if not active:
                    status('paused')
                    return 75
            else:
                for task in tasks:
                    if task in ready or task in checking or now < retry.get(task, 0):
                        continue
                    if (a.data / task / 'provenance.json').is_file():
                        checking[task] = hasher.submit(accepted, a, task)
                    else:
                        retry[task] = now + opts.poll_seconds
                for lane, worker in lanes.items():
                    if lane in active:
                        continue
                    busy = {v[0] for v in active.values()}
                    r = next_row(rows, lane == 'tree', ready, done, busy, failed, a.no_tune)
                    if r:
                        active[lane] = (r['run'], worker.submit(fit_one, a, r, lane))

            if len(done) == len(rows) and len(ready) == len(tasks) and not active:
                status('checking')
                return 0
            if not active and not checking:
                if failed:
                    status('failed')
                    raise RuntimeError('inspect error-*.json and resume unchanged')
                if idle_since is None:
                    idle_since = now
                if opts.idle_minutes and now - idle_since >= 60 * opts.idle_minutes:
                    status('paused')
                    return 75
            else:
                idle_since = None
            status('training' if active else 'waiting')
            delay = max(0., min(opts.poll_seconds, deadline - now))
            jobs = [v[1] for v in active.values()] + list(checking.values())
            if jobs:
                wait(jobs, timeout=delay or 1., return_when=FIRST_COMPLETED)
            else:
                time.sleep(delay)


def finish(a, rows, pins, devices, deadline):
    current, errors = run.audit(a, rows)
    require(not errors and current == pins, f'inputs changed or unavailable {errors}')
    path = a.out / 'manifest.json'
    require(load(path) == dict(**signature(a, rows), data=pins), 'manifest mismatch')
    models = {r['run']: receipt(a, r) for r in rows}
    require(a.demo or len(models) == 423, 'incomplete production gate')
    seal = dict(models=models, manifest_sha256=digest(path))
    freeze = a.out / 'freeze.json'
    if freeze.exists():
        require(load(freeze) == seal, 'post-freeze change')
    else:
        require(a.action != 'score', 'missing freeze')
        dump(freeze, seal)
    def status(state):
        dump(a.out / 'rolling.json', dict(state=state, fits=len(models), total=len(rows),
             verified=sorted(pins), updated=time.time()))
    if a.action == 'train':
        status('frozen')
        return 0
    if time.time() >= deadline:
        status('paused')
        return 75
    status('scoring')
    try:
        run.dispatch(a, rows, 'score', devices, deadline)
    except ValueError as exc:
        if 'dispatch limit reached' in str(exc):
            status('paused')
            return 75
        raise
    from report import summarize
    summarize(a.out, rows)
    status('complete')
    return 0


def execute(a, opts):
    deadline = time.time() + a.max_hours * 3600 if a.max_hours else math.inf
    rows = run.rows_for(a)
    require(a.demo or len(rows) == 423, 'production requires all 423 rows')
    a.out.mkdir(parents=True, exist_ok=True)
    with run.exclusive(a.out / '.lock'):
        freeze = a.out / 'freeze.json'
        require(freeze.exists() or a.action != 'score', 'missing global freeze')
        devices = run.active_devices(a)
        pins = open_manifest(a, rows)
        if not freeze.exists():
            lanes = [f'cpu-{i}' for i in range(opts.cpu_workers)] if a.devices == 'cpu' else devices
            code = train(a, opts, rows, lanes, pins, deadline)
            if code:
                return code
        return finish(a, rows, pins, devices, deadline)


if __name__ == '__main__':
    sys.exit(execute(*parse()))
