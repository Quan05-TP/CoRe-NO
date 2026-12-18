"""Read-only pre-seal checks for Chronos inputs and prediction receipts.

python -B -m chronos.verify RAW PUBLIC ROOT [--arms ...] [--seeds ...]

Supply the predeclared arms and seeds to detect an entire missing arm or
seed. Otherwise the axes are inferred across all layouts. SHA-256 covers
the raw archives, but the test response array is never opened. Receipts
bind file contents; they cannot attest to a worker's actual file accesses.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np

from . import audit, panel


TASKS = panel.FAMILIES + ("RBv",)
NEURAL = ("FNO", "UNet", "ConvGRU", "MLP")
KEY = re.compile(r"([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)\.(0|[1-9][0-9]*)")
_check = audit._check


def _sha(path):
    _check(path.is_file() and not path.is_symlink(), "missing or linked "+path.name)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _json(path):
    data = json.loads(audit._read(path), object_pairs_hook=audit._unique)
    _check(isinstance(data, dict), "expected JSON object "+path.name)
    return data


def _sources(task):
    return [task] if task=="RBv" else [t for t in panel.FAMILIES if t!=task]


def _exports(raw, public, tasks):
    manifest = _json(public/"manifest.json")
    required = {f"{t}.{s}.npz" for task in tasks for t in _sources(task)
                for s in ("train","val")} | {f"{t}.test.npz" for t in tasks}
    allowed = {f"{t}.{s}.npz" for t in TASKS for s in ("train","val","test")}
    _check(required<=manifest.keys()<=allowed and
           set(manifest)=={p.name for p in public.glob("*.npz")}, "public inventory")
    pins, counts, paired = {}, {}, {}
    for task in TASKS:
        names = sorted(k for k in manifest if k.startswith(task+"."))
        if not names:
            continue
        meta = _json(raw/(task+".source.json"))
        _check(meta.get("task")==task, "source identity "+task)
        seen = set()
        for name in names:
            split = name.split(".")[1]
            part = meta["splits"][split]
            n = part["count"]
            _check(type(n) is int and n>0, "invalid count "+name)
            source, export = _sha(raw/name), _sha(public/name)
            _check(source==part["sha256"] and manifest[name]==[source,export],
                   "archive digest mismatch "+name)
            with np.load(raw/name,allow_pickle=False) as a, np.load(public/name,allow_pickle=False) as b:
                fields = ["x"] if split=="test" else ["x","y"]
                _check(sorted(b.files)==fields, "unexpected public fields "+name)
                ids = a["group"]
                _check(ids.shape==(n,) and ids.dtype.kind=="U" and len(set(ids))==n and
                       all(i.strip() for i in ids) and seen.isdisjoint(ids) and
                       ("ranges" not in part or set(part["ranges"])==set(ids)),
                       "trajectory mismatch "+name)
                seen.update(ids)
                for key in fields:
                    left,right = a[key],b[key]
                    shape = (n,3,20,20) if key=="x" else (n,100)
                    _check(left.dtype==right.dtype==np.dtype("float32") and
                           left.shape==right.shape==shape and np.isfinite(left).all() and
                           np.array_equal(left,right), "changed "+key+" or row order "+name)
                    if key=="x":
                        _check(not left[:,:,5:15,5:15].any(), "exposed interior "+name)
                        if task in ("RB","RBv"):
                            current = (ids.tolist(),audit._sha(left.tobytes()))
                            _check(paired.setdefault(split,current)==current,
                                   "misaligned buoyancy and velocity "+split)
            pins[name],counts[name] = export,n
    return pins,counts


def _files(directory, suffix):
    _check(directory.is_dir() and not directory.is_symlink(), "missing or linked "+str(directory))
    keys = set()
    for p in directory.glob("*"+suffix):
        match = KEY.fullmatch(p.stem)
        _check(match and p.suffix==suffix, "invalid key "+p.name)
        task,arm,seed = match.groups()
        keys.add((task,arm,int(seed)))
    return keys


def verify(raw, public, root, tasks=TASKS, arms=None, seeds=None):
    raw,public,root = map(Path,(raw,public,root))
    tasks = list(tasks)
    _check(tasks and len(set(tasks))==len(tasks) and set(tasks)<=set(TASKS), "invalid tasks")
    _check(all(p.is_dir() and not p.is_symlink() for p in (raw,public,root)),
           "missing or linked directory")
    pins,counts = _exports(raw,public,tasks)
    contract = root/"neural.json"
    neural = _json(contract) if contract.exists() or contract.is_symlink() else {}
    inputs = {}
    for t in tasks:
        names = [f"{u}.{s}.npz" for u in _sources(t) for s in ("train","val")]+[f"{t}.test.npz"]
        inputs[t] = {k:pins[k] for k in names}
        file = root/f"neural.{t}.inputs.json"
        if file.exists() or file.is_symlink():
            _check(_json(file)==inputs[t], "invalid neural inputs "+t)
    inventories = {}
    for layout in panel.LAYOUTS:
        folder = root/layout
        _check(not folder.is_symlink(), "linked layout "+layout)
        keys = _files(folder/"pred",".npz")
        _check(keys and keys==_files(folder/"timing",".json"), "unmatched receipts "+layout)
        inventories[layout] = keys
    union = set.union(*inventories.values())
    tasks,arms,seeds = audit._axis(tasks, {k[1] for k in union} if arms is None else arms,
                                   {k[2] for k in union} if seeds is None else seeds)
    expected = set(itertools.product(tasks,arms,seeds))
    for layout,keys in inventories.items():
        _check(keys==expected, "incomplete or unexpected matrix "+layout)
        folder = root/layout
        for task,arm,seed in sorted(keys):
            key = f"{task}.{arm}.{seed}"
            row = _json(folder/"timing"/(key+".json"))
            digest = _sha(folder/"pred"/(key+".npz"))
            _check(row.get("prediction_sha256")==digest, "prediction digest mismatch "+key)
            _check(row.get("inputs")==inputs[task], "invalid inputs "+key)
            values = dict(task=task,arm=arm,seed=seed,layout=layout)
            _check(all(row.get(k)==v for k,v in values.items()), "wrong timing identity "+key)
            if arm in NEURAL:
                _check(all(k in row and row[k]==v for k,v in neural.items()),
                       "changed neural configuration "+key)
                sizes = {s:sum(counts[k] for k in inputs[task] if k.endswith("."+s+".npz"))
                         for s in ("train","val","test")}
                _check(all(row.get(k,v)==v for k,v in sizes.items()), "wrong sample count "+key)
    return dict(tasks=tasks,arms=arms,seeds=seeds,layouts=list(panel.LAYOUTS),
                archives=len(pins),predictions=len(expected)*len(inventories))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","public","root"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    parser.add_argument("--arms",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int)
    print(json.dumps(verify(**vars(parser.parse_args())),sort_keys=True))
