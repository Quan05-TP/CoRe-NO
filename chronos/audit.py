"""Seal a complete forecast matrix and generate verified per-trajectory scores.

Use --freeze-only first to save the seal SHA-256 outside the experiment
directory. Repeat the same invocation with --digest HEX to open the target
archives. The default makes both passes in one run. Each score is published
atomically. A retry checks every existing result before filling missing rows.

Predictions follow the raw file's trajectory order. A prediction-only file
cannot independently certify ordering or the provenance of a trained model.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import itertools
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def _unique(pairs):
    out = dict(pairs)
    _check(len(out)==len(pairs), "duplicate manifest key")
    return out


def _read(path):
    _check(path.is_file() and not path.is_symlink(), "missing or linked file "+path.name)
    return path.read_bytes()


def _publish(path, data, temp):
    """Install only complete files without replacing an existing receipt."""
    if not path.exists():
        p = temp/path.name
        p.write_bytes(data)
        try:
            os.link(p,path)
        except FileExistsError:
            pass
    _check(_read(path)==data, "conflicting receipt "+path.name)


def _axis(tasks, arms, seeds):
    axes = list(map(list,(tasks,arms,seeds)))
    for items in axes:
        _check(items and len(set(items))==len(items), "empty or repeated axis")
    _check(all(isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9_-]+",x)
               for x in axes[0]+axes[1]),"invalid task or arm")
    _check(all(type(x) is int and x>=0 for x in axes[2]),"invalid seed")
    return [sorted(items) for items in axes]


def _sources(raw, tasks):
    """Inspect source manifests and development archives without reading test data."""
    pins, info = {}, {}
    for task in tasks:
        name = task+".source.json"
        source = _read(raw/name)
        m = json.loads(source,object_pairs_hook=_unique)
        _check(m["task"]==task, "source task mismatch "+task)
        pins[name] = _sha(source)
        info[task] = m
        seen = set()
        for split in ("train","val","test"):
            part = m["splits"][split]
            n, pin = part["count"], part["sha256"]
            _check(type(n) is int and n>0 and re.fullmatch("[a-f0-9]{64}",pin),
                   "invalid source receipt "+task)
            if "ranges" in part:
                ids = set(part["ranges"])
                _check(len(ids)==n and seen.isdisjoint(ids), "repeated source IDs "+task)
                seen.update(ids)
            name = f"{task}.{split}.npz"
            if split!="test":
                _check(_sha(_read(raw/name))==pin, "changed source "+name)
            pins[name] = pin
    if {"RB","RBv"} <= set(tasks):
        _check(info["RBv"]["exterior_manifest"]==pins["RB.source.json"],
               "different buoyancy source")
    return pins, info


def _inventory(raw, root, tasks, arms, seeds):
    tasks,arms,seeds = _axis(tasks,arms,seeds)
    pred = root/"pred"
    expected = {f"{t}.{a}.{s}.npz":t for t,a,s in itertools.product(tasks,arms,seeds)}
    _check(pred.is_dir() and not pred.is_symlink()
           and {p.name for p in pred.glob("*.npz")}==set(expected),
           "incomplete or unexpected prediction inventory")
    sources, info = _sources(raw,tasks)
    pins, values = {}, {}
    for name,task in expected.items():
        data = _read(pred/name)
        n = info[task]["splits"]["test"]["count"]
        with np.load(BytesIO(data),allow_pickle=False) as packet:
            _check(packet.files==["pred"],"expected only pred in "+name)
            v = packet["pred"]
        _check(v.dtype==np.dtype("float32") and v.shape==(n,100) and np.isfinite(v).all(),
               "invalid forecast "+name)
        pins[name],values[name] = _sha(data),v
    stamp = dict(version=1,tasks=tasks,arms=arms,seeds=seeds,sources=sources,
                 predictions=pins,code_sha256=_sha(Path(__file__).read_bytes()),
                 metric="physical per-trajectory RMSE over 10x10 and central 6x6")
    return _encode(stamp),info,values


def freeze(raw, root, tasks, arms, seeds):
    raw,root = Path(raw),Path(root)
    content,_,_ = _inventory(raw,root,tasks,arms,seeds)
    seal = root/"seal.json"
    if not seal.exists():
        _check(not (root/"scored.json").exists() and not any((root/"scores").glob("*.npz")),
               "existing results without a seal")
    with TemporaryDirectory(dir=root) as tmp:
        _publish(seal,content,Path(tmp))
    return _sha(content)


def _targets(raw, info):
    # Pin all requested archives before decompressing the first held-out label.
    archives = {}
    for task,m in info.items():
        data = _read(raw/(task+".test.npz"))
        _check(_sha(data)==m["splits"]["test"]["sha256"], "changed test source "+task)
        archives[task] = data
    out = {}
    for task,data in archives.items():
        part = info[task]["splits"]["test"]
        n = part["count"]
        with np.load(BytesIO(data),allow_pickle=False) as packet:
            _check(sorted(packet.files)==["group","x","y"],"invalid test panel "+task)
            y,g = packet["y"],packet["group"]
        _check(y.dtype==np.dtype("float32") and y.shape==(n,100)
               and np.isfinite(y).all(),"invalid targets "+task)
        _check(g.dtype.kind=="U" and g.shape==(n,) and len(set(g))==n
               and all(s.strip() for s in g), "invalid group IDs "+task)
        if "ranges" in part:
            _check(set(g)==set(part["ranges"]),"source group mismatch "+task)
        out[task] = y.astype(float),g
    if {"RB","RBv"} <= set(out):
        _check(np.array_equal(out["RB"][1],out["RBv"][1]), "misaligned RB and RBv")
    return out


def _packet(pred, target, group):
    diff = pred-target
    errors = np.sqrt(np.mean(diff**2,axis=1))
    core = np.sqrt(np.mean(diff.reshape(-1,10,10)[:,2:8,2:8]**2,axis=(1,2)))
    f = BytesIO()
    np.savez(f,errors=errors,core=core,group=group)
    return f.getvalue()


def score(raw, root, tasks, arms, seeds, digest):
    raw,root = Path(raw),Path(root)
    seal = _read(root/"seal.json")
    _check(digest==_sha(seal),"untrusted seal")
    content,info,predictions = _inventory(raw,root,tasks,arms,seeds)
    _check(content==seal, "inputs changed after sealing")
    folder = root/"scores"
    folder.mkdir(exist_ok=True)
    _check(not folder.is_symlink(),"linked scores directory")
    present = {p.name for p in folder.glob("*.npz")}
    _check(present<=set(predictions),"unexpected score inventory")
    final = root/"scored.json"
    if final.exists():
        stamp = json.loads(_read(final),object_pairs_hook=_unique)
        _check(stamp["seal"]==digest and set(stamp["scores"])==set(predictions),
               "inconsistent completed score manifest")
        for name in present:
            _check(_sha(_read(folder/name))==stamp["scores"][name],"changed score "+name)
    targets = _targets(raw,info)
    packets = {name:_packet(v,*targets[name.split(".")[0]]) for name,v in predictions.items()}
    result = dict(seal=digest,scores={k:_sha(b) for k,b in packets.items()},
                  predictions=len(packets),numpy=np.__version__)
    data = _encode(result)
    if final.exists():
        _check(_read(final)==data,"changed completed score manifest")
    for name in present:
        _check(_read(folder/name)==packets[name],"changed score "+name)
    with TemporaryDirectory(dir=root) as temp:
        for name in sorted(set(packets)-present):
            _publish(folder/name,packets[name],Path(temp))
        _check({p.name for p in folder.glob("*.npz")}==set(predictions),"missing scores")
        _publish(final,data,Path(temp))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--tasks",nargs="+",required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--freeze-only",action="store_true")
    modes.add_argument("--digest")
    a=vars(p.parse_args())
    only=a.pop("freeze_only")
    pin=a.pop("digest") or freeze(**a)
    print(pin,flush=True)
    if not only:
        print("scored",score(**a,digest=pin)["predictions"],flush=True)
