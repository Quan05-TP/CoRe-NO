"""Paired trajectory, crossed seed and parameter-block reviews of score receipts.

Each root contains one observation layout. All comparisons use identical
trajectory draws for the method and every eligible control. The best control
is selected anew in every task and replicate. The macro estimate averages
ratios with equal weight for each of the three forecast families.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


BOOT = 51731
FAMILIES = ("CFD", "Acoustic", "RB")
METRICS = ("errors", "core", "change")
PATTERN = re.compile(r"([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)\.(0|[1-9][0-9]*)\.npz")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(root):
    folder = Path(root)/"scores"
    _require(folder.is_dir() and not folder.is_symlink(), "missing score directory")
    arrays, groups, metrics, pins = {}, {}, {}, {}
    for path in sorted(folder.glob("*.npz")):
        m = PATTERN.fullmatch(path.name)
        _require(m and path.is_file() and not path.is_symlink(), "invalid score file "+path.name)
        t, a, s = m.groups()
        key = t, a, int(s)
        raw = path.read_bytes()
        pins[path.name] = _sha(raw)
        with np.load(BytesIO(raw), allow_pickle=False) as d:
            _require({"group","errors","core"} <= set(d.files)
                     and len(set(d.files)) == len(d.files), "invalid fields "+path.name)
            g = d["group"]
            _require(g.ndim == 1 and g.size >= 2 and g.dtype.kind in "US",
                     "invalid trajectory IDs "+path.name)
            labels = tuple(g.astype(str).tolist())
            _require(all(x.strip() for x in labels) and len(set(labels)) == len(labels),
                     "empty or repeated trajectory "+path.name)
            _require(labels == groups.setdefault(t,labels), "different group order "+path.name)
            fields = tuple(k for k in METRICS if k in d.files)
            _require(fields == metrics.setdefault(t,fields), "partial metric "+path.name)
            data = {}
            for k in fields:
                v = d[k]
                _require(v.shape == g.shape and v.dtype.kind in "fiu"
                         and np.isfinite(v).all() and (v>=0).all(), "invalid "+k+" "+path.name)
                data[k] = v.astype(float)
            arrays[key] = data
    _require(arrays, "empty score directory")
    seal = Path(root)/"seal.json"
    final = Path(root)/"scored.json"
    if seal.exists() or final.exists():
        _require(all(p.is_file() and not p.is_symlink() for p in (seal,final)),
                 "incomplete scoring receipts")
        raw = seal.read_bytes()
        completed = json.loads(final.read_bytes())
        _require(completed["seal"] == _sha(raw) and completed["scores"] == pins
                 and set(json.loads(raw)["predictions"]) == set(pins),
                 "scoring receipt mismatch")
    tasks, arms, seeds = [sorted(set(col)) for col in zip(*arrays)]
    _require(len(seeds)==8 and set(arrays)==set(itertools.product(tasks,arms,seeds)),
             "incomplete score matrix or expected eight seeds")
    if "RB" in groups and "RBv" in groups:
        _require(set(groups["RB"])==set(groups["RBv"]), "RBv trajectory mismatch")
    values = {(t,k):np.array([[arrays[t,a,s][k] for s in seeds] for a in arms])
              for t in tasks for k in metrics[t]}
    return values, groups, arms, seeds, pins


def _blocks(task, labels):
    if task not in ("RB","RBv"):
        return np.arange(len(labels))
    names = []
    for g in labels:
        m = re.search(r"Rayleigh_([.eE+\d-]+)_Prandtl_([.eE+\d-]+)[_-]\d+$", g)
        _require(m, "missing Rayleigh/Prandtl combination in "+g)
        names.append(tuple(map(float, m.groups())))
    ids = {k:i for i,k in enumerate(sorted(set(names)))}
    _require(len(ids)>1, "need at least two physical conditions")
    return np.array([ids[k] for k in names])


def _counts(n, draws, rng):
    return rng.multinomial(n, np.full(n,1./n), size=draws)/n


def _draw(task, labels, values, draws):
    """Return a common set of draws for all methods and all comparisons."""
    _require(isinstance(draws,int) and draws>=100,"need at least 100 draws")
    _,nseed,n = values.shape
    stream = "RB" if task=="RBv" else task
    rng = np.random.default_rng([BOOT,int(_sha(stream.encode())[:8],16)])
    obs = _counts(n, draws, rng)
    seed = _counts(nseed, draws, np.random.default_rng(BOOT))
    by_seed = values.mean(2).T
    means = values.mean(1)
    paired = obs @ means.T
    crossed = np.empty_like(paired)
    for i in range(0,draws,256):
        take = slice(i,i+256)
        sample = np.einsum("bn,asn->bas",obs[take],values)
        crossed[take] = np.einsum("bas,bs->ba",sample,seed[take])
    ids = _blocks(task,labels)
    nb = int(ids.max())+1
    blocked = paired
    if task in ("RB","RBv"):
        # Keep every trajectory of a sampled parameter setting together.
        # Renormalization by sampled size preserves the trajectory estimand.
        weights = _counts(nb,draws,rng)[:,ids]
        blocked = (weights / weights.sum(1,keepdims=True)) @ means.T
    return dict(point=by_seed.mean(0),seed=by_seed,main=paired,block=blocked,
                crossed=crossed), nb


def _contrast(sample, main, controls):
    result = {}
    for key, v in sample.items():
        best = v[...,controls].min(-1)
        _require((best>0).all(), "undefined ratio with zero control error")
        result[key] = v[...,main]/best
    return result


def _pool(items):
    return {k:np.mean([x[k] for x in items],axis=0) for k in items[0]}


def _row(metric, task, primary, name, ratio, count, nb, n_task, control="", x=None, y=None):
    by_seed = ratio["seed"]
    win = int((by_seed < 1.).sum())
    row = dict(metric=metric, task=task, primary=primary, comparison=name, control=control,
               error=x, control_error=y, ratio=ratio["point"], gain_pct=100.*(1.-ratio["point"]),
               tasks=n_task, trajectories=count, blocks=nb, seeds=len(by_seed), seed_wins=win,
               seed_ties=int((by_seed==1.).sum()), seed_min=by_seed.min(), seed_max=by_seed.max())
    for key in ("main","block","crossed"):
        row[key+"_lo95"],row[key+"_hi95"] = np.quantile(ratio[key],[.025,.975])
    row["stable"] = bool(win==8 and max(row[k+"_hi95"] for k in ("main","block","crossed"))<1.)
    return row


def _evaluate(values, groups, arms, primary, choices, draws):
    rows = []
    main = arms.index(primary)
    for k in METRICS:
        tasks = sorted(t for t,metric in values if metric==k)
        if not tasks:
            continue
        # RBv shares the same trajectories as RB. It is a separate probe.
        macro = [t for t in tasks if t!="RBv"]
        results = {}
        for task in tasks:
            sample,nb = _draw(task, groups[task], values[task,k], draws)
            point = sample["point"]
            for name,eligible in choices.items():
                idx = [arms.index(a) for a in eligible]
                winner = idx[int(np.argmin(point[idx]))]
                ratio = _contrast(sample,main,idx)
                rows.append(_row(k,task,primary,name,ratio,len(groups[task]),nb,1,
                                 arms[winner],point[main],point[winner]))
                results[task,name] = ratio
        if macro:
            for name in choices:
                ratios = _pool([results[t,name] for t in macro])
                rows.append(_row(k,"all",primary,name,ratios,None,None,len(macro)))
    return rows


def _csv(path, rows, fields=None):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(root, primary, external, draws=10000):
    """Write detail, summary and fixed tables. Return the output directory."""
    root = Path(root)
    values,groups,arms,seeds,pins = _read(root)
    external = sorted(external)
    _require(primary in arms and external and len(set(external))==len(external)
             and set(external) <= set(arms)-{primary}, "invalid primary or external controls")
    controls = [a for a in arms if a!=primary]
    choices = {"external":external, "all_controls":controls}
    _require(set(controls).isdisjoint(choices), "reserved control name")
    choices.update({a:[a] for a in controls})
    rows = _evaluate(values,groups,arms,primary,choices,draws)
    tables = dict(detail=[], summary=[], fixed=[])
    for r in rows:
        table = "fixed" if r["comparison"] in controls else (
                "summary" if r["task"]=="all" else "detail")
        tables[table].append(r)
    dest = root/"report"
    _require(not dest.exists(),"report directory already exists")
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)/"report"
        stage.mkdir()
        for table,data in tables.items():
            _csv(stage/(table+".csv"), data, list(rows[0]))
        info = dict(arms=arms,primary=primary,external=external,seeds=seeds,draws=draws,
                    trajectories={t:len(g) for t,g in groups.items()},
                    macro_tasks={k:[t for t in sorted(groups) if (t,k) in values and t!="RBv"]
                                 for k in METRICS},
                    scores=pins, bootstrap_seed=BOOT, numpy=np.__version__,
                    code_sha256=_sha(Path(__file__).read_bytes()),
                    outputs={p.name:_sha(p.read_bytes()) for p in stage.iterdir()},
                    notes=["A positive gain means lower error. Intervals apply to error ratios.",
                           "Controls are reselected per task, seed and bootstrap draw.",
                           "Objects, paired seed-object draws and whole RB parameter blocks give pointwise intervals.",
                           "Trajectories receive equal weight. Seeds do not increase the independent sample count.",
                           "The macro score equally averages task ratios. RBv is excluded as a related probe.",
                           "No multiple testing adjustment is applied. Intervals condition on these tasks."])
        (stage/"audit.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n", encoding="utf8")
        stage.rename(dest)
    return dest


def compare(one_root, three_root, primary, draws=10000, out=None):
    """Return paired rows for the same method. Positive gains favor three_root."""
    inputs = []
    for root in (one_root,three_root):
        values,groups,arms,seeds,pins = _read(root)
        _require(primary in arms, "primary missing from layout")
        stamp = Path(root)/"report"/"audit.json"
        if stamp.exists():
            _require(json.loads(stamp.read_bytes())["scores"]==pins,"changed scores after report")
        inputs.append(({k:v[arms.index(primary)] for k,v in values.items()}, groups, seeds))
    (one,g1,s1),(three,g3,s3) = inputs
    _require(set(one)==set(three) and s1==s3,"unmatched tasks, metrics or seeds")
    joint = {}
    for (t,k),v in three.items():
        idx = {g:i for i,g in enumerate(g1[t])}
        _require(set(idx)==set(g3[t]),"unmatched IDs "+t)
        joint[t,k] = np.stack((v,one[t,k][:,[idx[g] for g in g3[t]]]))
    rows = _evaluate(joint,g3,["three","one"],"three",{"paired":["one"]},draws)
    for row in rows:
        row.update(primary=primary,control=primary,reference=Path(one_root).name,
                   candidate=Path(three_root).name)
    dest = Path(out) if out else Path(three_root)/"report"/("paired_"+Path(one_root).name+".csv")
    dest.parent.mkdir(parents=True,exist_ok=True)
    _csv(dest,rows)
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--primary",required=True)
    p.add_argument("--external",nargs="+")
    p.add_argument("--draws",type=int,default=10000)
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    if a.reference:
        print(len(compare(a.reference,a.root,a.primary,a.draws,a.out)), "paired rows")
    elif a.external:
        print(report(a.root,a.primary,a.external,a.draws))
    else:
        p.error("supply --reference or --external")
