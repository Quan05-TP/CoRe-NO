"""Fresh, retrospective development holdouts for the existing 423 inputs.

Only the caller invokes score after freezing all new models. The earlier
experiment used some of these cases for training or validation, so the new
evaluation is not an independent external blind test.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

try:
    from .. import other_data as data, public_data
except ImportError:  # Also support the original runner's top-level imports.
    import other_data as data
    import public_data


VERSION = 'private-cohort-v1'
TASKS = ('LDC', 'HX', 'AR')
MAX_CORE = 4096
require = data.require
digest = data.digest


def _hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _checked(path, pin):
    require(not path.is_symlink() and path.is_file() and digest(path) == pin,
            'input integrity failure: ' + path.name)
    return path


def _select(task, groups):
    """Hash by group, never by individual rows. Approximately 90/10."""
    unique = sorted(set(map(str, groups)), key=lambda g: _hash(f'{VERSION}/{task}/{g}'))
    require(len(unique) >= 2, 'too few independent groups')
    dev = set(unique[:max(1, (len(unique)+5)//10)])
    is_dev = np.array([g in dev for g in groups])
    return np.flatnonzero(~is_dev), np.flatnonzero(is_dev)


def _partition(arrays, task):
    tr, va = _select(task, arrays['group'])
    def take(idx):
        return {k: arr if k == 'q' and arr.ndim == 2 else arr[idx] for k, arr in arrays.items()}
    return {'train': take(tr), 'val': take(va)}


def _info(groups):
    names = list(map(str, groups))
    return dict(count=len(names), groups=len(set(names)),
                fingerprint=_hash(json.dumps(names, separators=(',', ':'))))


def _native(root, pins, task, scoring):
    """The original outer-ring training cases supply all supervision."""
    native, count = {'LDC': ('LDN', 42), 'HX': ('HXN', 40)}[task]

    def path(t, part):
        folder = root / 'data' / t
        doc = json.loads(_checked(folder / 'provenance.json', pins[t]).read_bytes())
        require(doc['task'] == t, 'wrong input task')
        return _checked(folder / (part+'.npz'), doc['splits'][part]['sha256'])

    with np.load(path(task, 'train'), allow_pickle=False) as f:
        source = {key: f[key] for key in ('x', 'q', 'y', 'group')}
    require(source['y'].shape[1] == count, 'source supervision changed')
    splits = _partition(source, task)
    with np.load(path(task, 'val'), allow_pickle=False) as sparse:
        held = sparse['group']
        # Never load the native dense fields during fitting.
        if scoring:
            with np.load(path(native, 'val'), allow_pickle=False) as full:
                x, q, y = full['x'], full['q'], full['y']
                sensors, center = public_data.sensors(q, count)
                require(np.array_equal(full['group'], held) and np.array_equal(x, sparse['x'])
                        and np.array_equal(q[sensors], sparse['q'])
                        and np.array_equal(q[sensors], source['q'])
                        and np.array_equal(y[:, sensors], sparse['y']), 'unaligned native fields')
                require(len(center) > 0 and not np.intersect1d(center, sensors).size, 'core overlap')
                splits['test'] = dict(x=x, q=q[center], y=y[:, center], group=held)
    return splits, held


def _air_plan(manifest):
    split = {t: data.air_partition(manifest, t) for t in ('AR', 'AG', 'AA', 'AF')}
    old_test = set().union(*(set(s['test']) for s in split.values()))
    # Geometry guards also cover a repeated shape at a different operating point.
    forbidden = {data.air_case(name)[0] for name in old_test}
    candidates = split['AR']['train'] + split['AR']['val']
    target = sorted(n for n in candidates if data.air_case(n)[0] not in forbidden)
    require(len(target) == 150 and not old_test.intersection(target), 'unexpected joint holdout')
    return split['AR'], target


def _sample(z, name, expected_x):
    """Sample uniformly over eligible nodes. Preserve original area weights."""
    require(np.array_equal(z['x'], expected_x), 'cache and sparse inputs differ')
    candidates = np.flatnonzero(z['core'] & ~z['wall'])
    require(len(candidates) > 0, 'no eligible core nodes')
    rng = np.random.default_rng(data.order(VERSION + '/core/' + name))
    ids = np.sort(rng.choice(candidates, min(len(candidates), MAX_CORE), replace=False))
    return tuple(z[key][ids] for key in ('q', 'y', 'weight'))


def _air_test(cache, meta, held, inputs):
    certificate = json.loads(_checked(cache / 'complete.json', meta['cache_certificate']).read_bytes())
    n = len(held)
    result = dict(x=np.stack([inputs[k] for k in held]), group=np.array([data.air_case(k)[0] for k in held]),
                  q=np.zeros((n, MAX_CORE, 2), 'f'), y=np.zeros((n, MAX_CORE, 4), 'f'),
                  mask=np.zeros((n, MAX_CORE), bool), weight=np.zeros((n, MAX_CORE), 'f'))
    wanted = {name + '.npz': i for i, name in enumerate(held)}
    seen = set()
    for j, batch in enumerate(certificate['batches']):
        require(batch['file'] == f'cases-{5*j:04d}.zip', 'bad cache member path')
        path = cache / batch['file']
        with zipfile.ZipFile(path) as z:
            matches = [k for k in z.namelist() if k in wanted]
            if not matches:
                continue
            _checked(path, batch['sha256'])
            for member in matches:
                i = wanted[member]
                require(i not in seen, 'repeated cache case')
                seen.add(i)
                with np.load(io.BytesIO(z.read(member)), allow_pickle=False) as one:
                    q, y, w = _sample(one, held[i], result['x'][i])
                require((w >= 0).all() and w.sum() > 0, 'empty weighted core')
                result['mask'][i, :len(q)] = True
                for key, arr in (('q', q), ('y', y), ('weight', w)):
                    result[key][i, :len(q)] = arr
    require(len(seen) == n, 'missing cache cases')
    return result


def _air(root, pins, scoring):
    cache, folder = root / 'air-cache', root / 'data' / 'AR'
    meta = json.loads(_checked(folder / 'provenance.json', pins['AR']).read_bytes())
    require(meta['task'] == 'AR', 'wrong air task')
    manifest = json.loads(_checked(cache / 'manifest.json', meta['manifest_sha256']).read_bytes())
    plan, held = _air_plan(manifest)
    keep = set(held)
    chunks, inputs = [], {}
    for part in ('train', 'val'):
        hashes = meta['splits'][part]['sha256']
        def load(k):
            path = folder / part / (k + '.npy')
            return np.load(_checked(path, hashes[path.name]), mmap_mode='r', allow_pickle=False)
        names = load('case').tolist()
        require(names == plan[part], 'case order changed')
        geom = load('geometry')
        require(geom.tolist() == [data.air_case(k)[0] for k in names], 'geometry mismatch')
        idx = np.asarray([n not in keep for n in names], dtype=bool)
        require(not load('core')[idx].any() and not load('wall')[idx].any() and load('mask')[idx].all(),
                'invalid sparse support')
        x = load('x')
        if scoring:
            inputs.update({k: x[i].copy() for i, k in enumerate(names) if k in keep})
        # Apply the holdout mask before any label statistic or tensor conversion.
        chunks.append(dict(x=x[idx], q=load('q')[idx], y=load('y')[idx],
                           group=geom[idx], weight=load('weight')[idx]))
    arrays = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    groups = np.array([data.air_case(k)[0] for k in held])
    require(arrays['y'].shape == (354, 256, 4) and len(set(groups)) == len(held),
            'unexpected source or holdout population')
    splits = _partition(arrays, 'AR')
    if scoring:
        splits['test'] = _air_test(cache, meta, held, inputs)
    return splits, groups


def _put(folder, name, value, previous=None):
    path = folder / name
    require(not path.is_symlink(), 'linked output')
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / name
        if name.endswith('.npz'):
            np.savez(staged, **value)
        else:
            staged.write_text(json.dumps(value, sort_keys=True, indent=2)+'\n', encoding='utf8')
        pin = digest(staged)
        if path.exists():
            if digest(path) == pin:
                return pin
            require(previous is not None and json.loads(path.read_bytes()) == previous,
                    'refusing to change existing ' + name)
            os.replace(staged, path)
        else:
            os.link(staged, path)
        return pin


def prepare(original: Path, target: Path, phase: str):
    """Pass the original zero423-v1 directory and a new experiment's data directory."""
    require(phase in ('fit', 'score'), 'unknown phase')
    original, target = Path(original).resolve(strict=True), Path(target).resolve()
    require(original != target and original not in target.parents, 'keep original experiment read-only')
    pins = json.loads((original / 'results' / 'manifest.json').read_bytes())['data']
    scoring = phase == 'score'
    output = {}
    for task in TASKS:
        folder = target / task
        require(not folder.is_symlink(), 'linked directory')
        if not scoring:
            folder.mkdir(parents=True, exist_ok=True)
        file = folder / 'cohort.json'
        old = json.loads(file.read_bytes()) if file.exists() else None
        require(not scoring or old is not None, 'prepare fit before score')
        if old is not None:
            for split in ('train', 'val', 'test'):
                if 'sha256' in old[split]:
                    _checked(folder / (split+'.npz'), old[split]['sha256'])
        splits, held = (_air(original, pins, scoring) if task == 'AR'
                        else _native(original, pins, task, scoring))
        tr, va = (set(splits[k]['group']) for k in ('train', 'val'))
        require(tr.isdisjoint(va) and (tr | va).isdisjoint(held), 'group overlap')
        source = {t: pins[t] for t in ({'LDC': ('LDC','LDN'), 'HX': ('HX','HXN'), 'AR': ('AR',)}[task])}
        meta = dict(task=task, version=VERSION, source=source, test=_info(held))
        for split in ('train', 'val'):
            part = splits[split]
            meta[split] = dict(**_info(part['group']), sha256=_put(folder, split+'.npz', part))
        if old is not None:
            pending = dict(old, test={k:v for k,v in old['test'].items() if k != 'sha256'})
            require(pending == meta, 'cohort definition changed')
        if scoring:
            meta['test']['sha256'] = _put(folder, 'test.npz', splits['test'])
        elif old is not None:
            meta = old
        _put(folder, 'cohort.json', meta, previous=old)
        output[task] = meta
    return output
