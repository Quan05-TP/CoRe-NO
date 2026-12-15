"""Frozen evaluation-only CH families, with independent initial/forcing seeds.

Call worker(root, index, device) once per GPU, then merge(root) on the
coordinator after all four workers complete. Use a fresh root and freeze
the models and evaluation rules before access. The smoke mode also exercises
all output resolutions, with a short integration and disjoint seeds.
"""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

if '.' in (__package__ or ''):
    from ..cht import generate as gen
    from ..other_data import digest, require, save_split
else:
    from cht import generate as gen
    from other_data import digest, require, save_split


def _cases(smoke):
    pairs = []
    for label, base in [('id', 9415000), ('ood', 9425000)]:
        for i in range(2 if smoke else 16):
            seed = base + i + (100000 if smoke else 0)
            pairs.append((f'test-{label}-blind-{seed}', seed))
    old = [pair for flag in (False, True) for pair in gen.cases(flag)]
    for idx in (0, 1):
        keys = {p[idx] for p in pairs}
        require(len(keys) == len(pairs) and keys.isdisjoint(p[idx] for p in old),
                'repeated CH family or seed')
    return pairs


def _config(smoke):
    src = Path(gen.__file__)
    return dict(smoke=smoke, height=128, dt=.001 if smoke else .1,
                refine_pairs_per_test_stratum=0, generator_sha256=digest(src),
                physics_sha256=digest(src.with_name('physics.py')),
                evaluation_sha256=digest(__file__))


def _paths(root, smoke):
    prefix = 'blind-smoke' if smoke else 'blind'
    return Path(root)/(prefix+'-pairs'), Path(root)/(prefix+'-data')


def worker(root, index, device, smoke=False):
    """Generate one quarter of the independent evaluation cases."""
    require(index in range(4), 'expected a worker index from 0 to 3')
    cache, data = _paths(root, smoke)
    require(not cache.is_symlink() and not data.is_symlink(), 'invalid CH output path')
    require(not (data/'CH').exists(), 'CH blind cohort already published')
    cache.mkdir(parents=True, exist_ok=True)
    settings = _config(smoke)
    device = torch.device(device)
    if device.type == 'cuda':
        if device.index is None:
            device = torch.device('cuda', index)
        torch.cuda.set_device(device)
    assigned = _cases(smoke)[index::4]
    for family, seed in assigned:
        gen.generate_case(cache, family, seed, settings, device)
    return len(assigned)


def _collect(cache, out, smoke):
    settings = _config(smoke)
    pairs = _cases(smoke)
    rows, groups, manifest = [], [], {}
    for family, seed in pairs:
        path = cache/(family+'.npz')
        info = json.loads(path.with_suffix('.json').read_text('utf8'))
        require(info['family'] == family and info['seed'] == seed and
                info['config'] == settings and info['sha256'] == digest(path)
                and info['heat_error'] < 1.e-10, 'inconsistent CH pair '+family)
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == {'x', 'pre', 'y', 'y2', 'y4', 'transport',
                                     'initial_profile'}, 'unexpected pair file')
            rows.append({k:z[k] for k in z.files})
        manifest[family] = {k:info[k] for k in ('seed', 'sha256', 'steps', 'heat_error')}
        groups.extend([family, family])

    def take(key):
        arr = np.concatenate([r[key] for r in rows], axis=0)
        require(len(arr) == len(groups) and np.isfinite(arr).all(), 'invalid '+key)
        return arr

    x, pre, coarse = take('x'), take('pre'), take('y')
    require(np.array_equal(x[..., :-1], pre[..., :-1]), 'pre changed drivers')
    require(np.array_equal(pre[::2, :, -1], pre[1::2, :, -1]), 'post-control leakage')
    splits = {}
    for name, tokens in [('test', x), ('test_pre', pre)]:
        splits[name] = save_split(out, name, tokens, gen.locations(32), coarse, groups)
    for factor in (2, 4):
        name = f'test_{factor}x'
        target = take(f'y{factor}')
        restricted = target.reshape(len(x), 32, factor, 64, factor).mean((2, 4))
        np.testing.assert_allclose(restricted.reshape(coarse.shape), coarse,
                                   rtol=1.e-11, atol=1.e-12)
        splits[name] = save_split(out, name, x, gen.locations(32*factor), target, groups)
    diag = out/'test_transport.npz'
    np.savez(diag, integrated_flux=take('transport'), initial_profile=take('initial_profile'),
             group=groups)
    return dict(task='CH', smoke=smoke, evaluation_only=True, scenario=settings,
                splits=splits, initial_families=len(pairs), family_records=manifest,
                group_protocol='two command programs per initial state, grouped by family',
                total_integrator_substeps=sum(v['steps'] for v in manifest.values()),
                max_heat_residual=max(v['heat_error'] for v in manifest.values()),
                test_transport_sha256=digest(diag))


def merge(root, smoke=False):
    """Atomically publish only the evaluation views, refusing to overwrite."""
    cache, data = _paths(root, smoke)
    require(not cache.is_symlink() and not data.is_symlink(), 'invalid CH output path')
    target = data/'CH'
    require(not target.exists() and not target.is_symlink(), 'CH blind cohort already published')
    data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        stage = Path(tmp)/'CH'
        stage.mkdir()
        provenance = _collect(cache, stage, smoke)
        (stage/'provenance.json').write_text(
            json.dumps(provenance, allow_nan=False, indent=2)+'\n', encoding='utf8')
        stage.rename(target)
    return data


def _smoke():
    """Check the evaluator on a disjoint, short-time CPU fixture."""
    if '.' in (__package__ or ''):
        from ..cht.score import diagnostic
        from ..episodes import View
    else:
        from cht.score import diagnostic
        from episodes import View
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(4):
            require(worker(root, i, 'cpu', smoke=True) == 1, 'smoke partition')
        data = merge(root, smoke=True)
        # This separate synthetic input is used only to exercise View's
        # shape and normalization checks, and contains no evaluation data.
        tr = root/'fixture'/'CH'
        tr.mkdir(parents=True)
        save_split(tr, 'train', np.zeros((2, 128, 10)), gen.locations(32)[gen.sensor_indices()],
                   np.zeros((2, 64, 1)), ['stub-0', 'stub-1'])
        train = View(tr.parent, 'CH', 'train')
        folder = data/'CH'
        require(not (folder/'train.npz').exists() and not (folder/'val.npz').exists(),
                'unexpected train/val data in blind cohort')
        for view in ('test', 'test_pre', 'test_2x', 'test_4x'):
            te = View(data, 'CH', view, train)
            rec = diagnostic(folder, view, te.y)
            require(rec['id']['families'] == rec['ood']['families'] == 2 and
                    rec['paired_response_error_rms'] == 0. and
                    rec['reference_slab_heat_rms'] < 1.e-8, 'invalid CH smoke score')
            print(view, te.y.shape, 'closure', rec['reference_slab_heat_rms'])
        try:
            merge(root, smoke=True)
        except ValueError:
            return
        raise AssertionError('second publication accepted')


if __name__ == '__main__':
    _smoke()
