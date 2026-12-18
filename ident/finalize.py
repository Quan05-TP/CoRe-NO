"""Join all prespecified and supplemental controls before opening scoring targets."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from . import audit, confidence, crossfield, families, neural, panels, response, review, runner, zero

LAYOUTS = ("dense", "sparse")
KINDS = ("within", "transfer", "probe")
ARMS = runner.BASE + response.ARMS + ("Adaptive",)
PREFIX = dict(within=("idF","idA"), transfer=("idZ2","idB"), probe=("idX",))


def paths(base, kind, layout):
    cache = "pure" if kind == "transfer" else ("cross" if kind == "probe" else "idData")
    root = base / (kind+"_"+layout)
    return root, base/cache/layout, tuple(crossfield.TASKS) if kind == "probe" else panels.TASKS


def copy_input(src, dest):
    audit._check(src.is_file() and not src.is_symlink(), "bad source "+str(src))
    if dest.exists():
        audit._check(panels.digest(src) == panels.digest(dest), "conflicting input "+str(src))
    else:
        shutil.copyfile(src, dest)


def verify_fits(base, kind, layout, root, tasks):
    folds = {}
    if kind == "transfer":
        for name, held in zero.transfer.FOLDS.items():
            _, source = zero._split(base/"idData", layout, name)
            for t in held:
                folds[t] = (name,source)
    jobs = {}
    for prefix in PREFIX[kind]:
        part = base/(prefix+layout)
        for path in sorted((part/"forecast").glob("*.npz")):
            with np.load(path, allow_pickle=False) as p:
                r = json.loads(p["meta"].item())
            t,a,s = r["task"],r["arm"],r["seed"]
            key = f"{t}.{a}.{s}"
            audit._check(path.stem == key and t in tasks and a in ARMS and s in runner.SEEDS,
                         "unexpected fit "+key)
            trained = a in neural.ARMS
            audit._check(r["budget"] == 90 and r["steps"] == (2048 if trained else 0)
                         and len(r["validation"]) == (8 if trained else 0), "wrong fit budget "+key)
            fit = key
            if kind == "transfer":
                family,source = folds[t]
                fit = f"{family}.{a}.{s}"
                audit._check(all(r[k] == v for k,v in source.items()) and r["fit"] == fit
                             and r["layout"] == layout and r["fold"] == family
                             and r["batch"] == (64 if trained else 0)
                             and r["weight"] == "weights/"+fit+".pt", "source mismatch "+key)
            weight = part/"weights"/(fit+".pt")
            audit._check(weight.is_file() and not weight.is_symlink(), "missing weights "+fit)
            pin = panels.digest(weight)
            if kind == "transfer":
                audit._check(r["weight_sha256"] == pin, "changed weights "+fit)
            spec = dict(arm=a, seed=s, params=r["params"], seconds=r["seconds"], sha256=pin)
            audit._check(jobs.setdefault(fit,spec) == spec, "inconsistent shared model "+fit)
            copy_input(path, root/"forecast"/path.name)
            if kind == "within" and a == "Resolve":
                for d,ext in (("dev",".json"),("weights",".pt")):
                    copy_input(part/d/(fit+ext), root/d/(fit+ext))
    count = (len(zero.transfer.FOLDS) if kind == "transfer" else len(tasks))*len(ARMS)*len(runner.SEEDS)
    audit._check(len(jobs) == count, "incomplete unique fit inventory")
    return jobs


def freeze(base, kind, layout):
    dest, cache, tasks = paths(base, kind, layout)
    audit._check(not dest.exists(), "require a new destination")
    with TemporaryDirectory(dir=base) as tmp:
        root = Path(tmp)/dest.name
        for d in ("forecast","weights","dev"):
            (root/d).mkdir(parents=True, exist_ok=True)
        jobs = verify_fits(base, kind, layout, root, tasks)
        stamp = dict(kind=kind, layout=layout, fits=len(jobs), forecasts=len(tasks)*len(ARMS)*8,
                     costs=audit._json(root/"fits.json", jobs),
                     seal=audit.commit(root, cache, tasks, ARMS, runner.SEEDS))
        for prefix in PREFIX[kind]:
            prior = base/(prefix+layout)/"seal.json"
            if prior.exists():
                a,b = [json.loads(p.read_bytes()) for p in (prior,root/"seal.json")]
                audit._check(a["cache"] == b["cache"] and
                             all(b["forecasts"][k] == v for k,v in a["forecasts"].items()),
                             "previous seal not preserved")
                stamp[prefix] = panels.digest(prior)
        if kind == "within":
            stamp["confidence"] = confidence.fit(cache, root, root/"calibration")
            prior = base/("cf"+layout)/"frozen.json"
            if prior.exists():
                audit._check(panels.digest(prior) == stamp["confidence"], "changed calibration")
        digest = audit._json(root/"frozen.json", stamp)
        root.rename(dest)
    return digest


def evaluate(base, kind, layout, digest):
    root,cache,_ = paths(base,kind,layout)
    stamp = audit._read(root/"frozen.json")
    audit._check(audit._sha(stamp) == digest, "untrusted digest")
    spec = json.loads(stamp)
    audit._check(spec["kind"] == kind and spec["layout"] == layout and
                 panels.digest(root/"fits.json") == spec["costs"], "altered panel receipt")
    if kind == "within":
        audit._check(panels.digest(root/"calibration"/"frozen.json") == spec["confidence"],
                     "altered calibration")
    labels = base/("cross" if kind == "probe" else "idData")/"labels"
    if not (root/"scored.json").exists():
        audit.score(root, cache, labels, spec["seal"])
    audit._check(panels.digest(root/"seal.json") == spec["seal"], "changed score target")
    if kind == "within":
        confidence.score(cache, root, root/"calibration", spec["confidence"])
    if not (root/"report").exists():
        review.review(root)
    if kind != "probe" and not (root/"families").exists():
        families.report(root)
    return panels.digest(root/"scored.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze","evaluate"))
    p.add_argument("base", type=Path)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("layout", choices=LAYOUTS)
    p.add_argument("--digest")
    args = vars(p.parse_args())
    if args.pop("mode") == "freeze":
        args.pop("digest")
        print(freeze(**args))
    else:
        print(evaluate(**args))
