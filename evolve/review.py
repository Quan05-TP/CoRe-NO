"""Seal two-lead forecasts, then score and compare methods on matched cases.

Save the hash printed by --freeze-only outside ROOT. Repeat with --digest
HEX before opening the targets. Omitting both runs the two stages in order.
The same seal may be used with several --primary names. This pins forecasts,
not the choice of a primary or the order and provenance of training examples.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import itertools
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from chronos import report as stats
from chronos.audit import _axis, _check, _encode, _publish, _read, _sha, _unique


METRICS = {
    "errors": "Per-trajectory RMSE over both leads and all 100 points",
    "lead1": "First lead RMSE over 100 points",
    "lead2": "Second lead RMSE over 100 points",
    "core": "Joint RMSE over both leads and the central 6 by 6 points",
    "shape": "Joint RMSE after subtracting each frame's own spatial mean",
    "change": "RMSE of (prediction2 - prediction1) minus (target2 - target1)",
}
SEEDS = tuple(range(8))


def _sources(raw, counts):
    pins = {}
    for t, n in counts.items():
        source, test = raw/f"{t}.source.json", raw/f"{t}.test.npz"
        if source.exists() or source.is_symlink():
            data = _read(source)
            info = json.loads(data, object_pairs_hook=_unique)
            part = info.get("splits", {}).get("test", {})
            _check(info.get("task", t) == t and part.get("count", n) == n
                   and re.fullmatch("[0-9a-f]{64}", part.get("sha256", "")),
                   "invalid source manifest "+t)
            pins[source.name] = _sha(data)
            pins[test.name] = part["sha256"]
        else:
            # No manifest is available. Hash opaque bytes, never decompress here.
            pins[test.name] = _sha(_read(test))
    return pins


def _inventory(raw, root, tasks, arms, seeds):
    tasks, arms, seeds = _axis(tasks, arms, seeds)
    _check(len(arms) >= 2 and not {"external","all_controls"}.intersection(arms),
           "need at least two non-reserved arms")
    expected = {f"{t}.{a}.{s}.npz": t for t,a,s in itertools.product(tasks,arms,seeds)}
    folder = root/"pred"
    _check(folder.is_dir() and not folder.is_symlink()
           and set(expected) == {p.name for p in folder.glob("*.npz")},
           "incomplete or unexpected prediction inventory")
    pins, predictions, counts = {}, {}, {}
    for name,t in expected.items():
        data = _read(folder/name)
        with np.load(BytesIO(data), allow_pickle=False) as packet:
            _check(packet.files == ["pred"], "expected only pred in "+name)
            v = packet["pred"]
        _check(v.dtype == np.float32 and v.ndim == 3 and v.shape[1:] == (2,100)
               and len(v) >= 2 and np.isfinite(v).all()
               and counts.setdefault(t,len(v)) == len(v), "invalid forecast "+name)
        pins[name], predictions[name] = _sha(data), v
    stamp = dict(version=1, tasks=tasks, arms=arms, seeds=seeds, counts=counts,
                 predictions=pins, sources=_sources(raw,counts), metrics=METRICS,
                 code_sha256=_sha(Path(__file__).read_bytes()),
                 statistics_sha256=_sha(Path(stats.__file__).read_bytes()))
    return stamp, predictions


def freeze(raw, root, tasks, arms, seeds=SEEDS):
    root = Path(root)
    stamp, _ = _inventory(Path(raw), root, tasks, arms, seeds)
    seal = root/"seal.json"
    if not seal.exists():
        _check(not (root/"scored.json").exists() and not any((root/"scores").glob("*.npz")),
               "existing results without a seal")
    data = _encode(stamp)
    with TemporaryDirectory(dir=root) as temp:
        _publish(seal, data, Path(temp))
    return _sha(data)


def _targets(raw, stamp):
    archives = {}
    for t in stamp["tasks"]:
        name = f"{t}.test.npz"
        data = _read(raw/name)
        _check(_sha(data) == stamp["sources"][name], "changed test source "+t)
        archives[t] = data
    result = {}
    for t, data in archives.items():
        n = stamp["counts"][t]
        with np.load(BytesIO(data), allow_pickle=False) as packet:
            _check(sorted(packet.files) == ["group","x","y"], "invalid test fields "+t)
            y,g = packet["y"],packet["group"]
        _check(y.dtype == np.float32 and y.shape == (n,2,100)
               and np.isfinite(y).all(), "invalid targets "+t)
        _check(g.dtype.kind in "US" and g.shape == (n,) and len(set(g)) == n
               and all(s.strip() for s in g), "invalid trajectory IDs "+t)
        labels = tuple(g.astype(str).tolist())
        stats._blocks(t,labels)
        result[t] = y.astype(float), labels
    return result


def _metrics(pred, target):
    error = pred.astype(float) - target
    def rms(v):
        return np.sqrt(np.mean(v.reshape(len(v),-1)**2, axis=-1))
    return dict(errors=rms(error), lead1=rms(error[:,0]), lead2=rms(error[:,1]),
                core=rms(error.reshape(-1,2,10,10)[:,:,2:8,2:8]),
                shape=rms(error-error.mean(axis=-1,keepdims=True)),
                change=rms(error[:,1]-error[:,0]))


def _score(raw, root, tasks, arms, seeds, digest):
    seal = _read(root/"seal.json")
    _check(_sha(seal) == digest, "untrusted seal")
    stamp, predictions = _inventory(raw, root, tasks, arms, seeds)
    _check(seal == _encode(stamp), "inputs changed after sealing")
    folder = root/"scores"
    folder.mkdir(exist_ok=True)
    _check(not folder.is_symlink() and {p.name for p in folder.glob("*.npz")} <= set(predictions),
           "unexpected score inventory")
    targets = _targets(raw, stamp)
    scores, hashes, unique = {}, {}, {}
    for name, pred in predictions.items():
        t, a, s, _ = name.split(".")
        y, labels = targets[t]
        unique.setdefault(t, {}).setdefault(a,set()).add(_sha(pred.tobytes()))
        metrics = _metrics(pred,y)
        scores[t,a,int(s)] = metrics
        stream = BytesIO()
        np.savez(stream, group=np.array(labels), **metrics)
        hashes[name] = stream.getvalue()
    receipt = dict(seal=digest, scores={k:_sha(v) for k,v in hashes.items()},
                   unique_predictions={t:{a:len(p) for a,p in d.items()} for t,d in unique.items()},
                   predictions=len(hashes), numpy=np.__version__)
    final = root/"scored.json"
    if final.exists():
        _check(_read(final) == _encode(receipt), "changed score manifest")
    with TemporaryDirectory(dir=root) as temp:
        for name, data in hashes.items():
            _publish(folder/name, data, Path(temp))
        _publish(final, _encode(receipt), Path(temp))
    groups = {t:g for t,(_,g) in targets.items()}
    values = {(t,k):np.array([[scores[t,a,s][k] for s in stamp["seeds"]]
                              for a in stamp["arms"]]) for t in groups for k in METRICS}
    return stamp, receipt, groups, values


def score(raw, root, tasks, arms, seeds, digest):
    return _score(Path(raw),Path(root),tasks,arms,seeds,digest)[1]


def _choices(arms, primary, external):
    controls = [a for a in arms if a != primary]
    _check(primary in arms, "missing primary "+primary)
    chosen = controls if external is None else sorted(external)
    _check(chosen and len(chosen) == len(set(chosen)) and set(chosen) <= set(controls),
           "invalid external controls for "+primary)
    return dict(external=chosen, all_controls=controls, **{a:[a] for a in controls})


def _rows(stamp, groups, values, choices, draws):
    arms = stamp["arms"]
    out = {p:[] for p in choices}
    for metric in METRICS:
        pooled = {(p,c):[] for p,d in choices.items() for c in d}
        for t,g in groups.items():
            sample, nb = stats._draw(t,g,values[t,metric],draws)
            point = sample["point"]
            valid = np.logical_and.reduce([np.all(v.reshape(-1,len(arms)) > 0,axis=0)
                                           for v in sample.values()])
            for (primary, name), aggregate in pooled.items():
                main = arms.index(primary)
                indices = [arms.index(a) for a in choices[primary][name]]
                best = indices[np.argmin(point[indices])]
                # Zero control errors have no well-defined relative gain.
                ratio = stats._contrast(sample,main,indices) if valid[indices].all() else None
                out[primary].append(_row(metric,t,primary,name,ratio,len(g),nb,1,
                                         arms[best],point[main],point[best],len(stamp["seeds"])))
                if t != "RBv":
                    aggregate.append(ratio)
        for (primary,name), aggregate in pooled.items():
            if aggregate:
                ratio = stats._pool(aggregate) if all(aggregate) else None
                out[primary].append(_row(metric,"all",primary,name,ratio,None,None,len(aggregate),
                                         "",None,None,len(stamp["seeds"])))
    return out


def _row(metric,t,primary,name,ratio,n,nb,nt,control,x,y,seeds):
    if ratio is not None:
        row = stats._row(metric,t,primary,name,ratio,n,nb,nt,control,x,y)
        row["stable"] = row["stable"] and seeds == 8
        return dict(row, defined=True)
    return dict(metric=metric, task=t, primary=primary, comparison=name, control=control,
                error=x, control_error=y, ratio=None, gain_pct=None, tasks=nt,
                trajectories=n, blocks=nb, seeds=seeds, seed_wins=None, seed_ties=None,
                seed_min=None, seed_max=None, main_lo95=None, main_hi95=None,
                block_lo95=None, block_hi95=None, crossed_lo95=None, crossed_hi95=None,
                stable=False, defined=False)


def _write(root, stamp, receipt, primary, external, rows, draws):
    dest = root/"report"/primary
    dest.mkdir(parents=True,exist_ok=True)
    _check(not dest.is_symlink() and not dest.parent.is_symlink(),"linked output directory")
    tables = dict(detail=[], summary=[], fixed=[])
    for r in rows:
        if r["comparison"] in ("external","all_controls"):
            tables["summary" if r["task"]=="all" else "detail"].append(r)
        else:
            tables["fixed"].append(r)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        packets = {}
        for name,items in tables.items():
            file = stage/(name+".csv")
            stats._csv(file,items,list(rows[0]))
            packets[file.name] = file.read_bytes()
        audit = dict(receipt, primary=primary, external=external, draws=draws,
                     metrics=METRICS, arms=stamp["arms"], seeds=stamp["seeds"],
                     trajectories=stamp["counts"], bootstrap_seed=stats.BOOT,
                     outputs={k:_sha(v) for k,v in packets.items()},
                     notes=[
                         "Primary endpoint is mean trajectory errors. Other endpoints are secondary.",
                         "Controls are reselected in each task and paired resample. Positive gain favors primary.",
                         "The macro averages task ratios equally, excluding any related RBv probe.",
                         "Intervals resample trajectories, whole RB parameter blocks, or crossed trajectories and seeds.",
                         "Seeds do not increase sample size. Identical predictions are not independent replications.",
                         "Intervals condition on the tested systems and frozen fits. They do not cover a new system.",
                         "No multiplicity correction. Additional primaries are exploratory.",
                         "A zero control error in any resample leaves the ratio undefined and stability false.",
                         "Stability requires eight seed wins and all three pointwise 95% upper limits below one.",
                     ])
        packets["audit.json"] = _encode(audit)
        publish = stage/"publish"
        publish.mkdir()
        for name,data in packets.items():
            _publish(dest/name, data, publish)
    return dest


def review(raw, root, tasks, arms, seeds=SEEDS, primary="Wave", external=None,
           draws=10000, digest=None):
    root = Path(root)
    names = [primary] if isinstance(primary,str) else list(primary)
    _check(names and len(names)==len(set(names)) and draws >= 100, "invalid primaries or draws")
    choices = {p:_choices(sorted(arms),p,external) for p in names}
    if digest is None:
        digest = freeze(raw,root,tasks,arms,seeds)
    stamp, receipt, groups, values = _score(Path(raw),root,tasks,arms,seeds,digest)
    rows = _rows(stamp,groups,values,choices,draws)
    return {p:_write(root,stamp,receipt,p,choices[p]["external"],rows[p],draws) for p in names}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--primary", action="extend", nargs="+")
    parser.add_argument("--external", nargs="+")
    parser.add_argument("--draws", type=int, default=10000)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze-only", action="store_true")
    modes.add_argument("--digest")
    args = parser.parse_args()
    inputs = args.raw,args.root,args.tasks,args.arms,args.seeds
    pin = args.digest if args.digest is not None else freeze(*inputs)
    print(pin,flush=True)
    if not args.freeze_only:
        for path in review(*inputs,args.primary or "Wave",args.external,args.draws,pin).values():
            print(path,flush=True)
