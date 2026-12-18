"""CPU-only retrospective replay. Commit forecasts before accessing scoring targets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from chronos.report import _blocks
from evolve import panel
from . import operator as model

PANELS = {"H3": ("latent_public", "latent_raw"),
          "H4": ("latent_public4", "latent_fourth"),
          "H5": ("latent_public5", "latent_fifth")}


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def forecast(work, run):
    files, inputs = {}, {}
    run.mkdir(parents=True, exist_ok=False)
    for h, (pub, _) in PANELS.items():
        for t in panel.TASKS:
            path = work / pub / (t+".test.npz")
            with np.load(path, allow_pickle=False) as z:
                if z.files != ["readings"] or z["readings"].shape != (64, 5, 15):
                    raise ValueError(path)
                readings = z["readings"].astype(float)
            mu = readings[:, -1:].mean(2, keepdims=True)
            sd = np.sqrt(((readings-mu)**2).mean((1,2), keepdims=True)).clip(1e-8)
            q = np.zeros((len(mu),5,20,20), dtype=np.float32)
            q[:, :, panel.MASK] = (readings-mu)/sd
            arms, log = model.predict(q)
            p = run / (h+"_"+t+".npz")
            np.savez(p, **{a:y*sd+mu for a,y in arms.items()}, sd=sd, log=json.dumps(log))
            files[p.name] = hashfile(p)
            inputs[p.name] = hashfile(path)
            print(h, t, flush=True)
    seal = dict(inputs=inputs, files=files,
                code={p.name:hashfile(p) for p in [Path(__file__), Path(model.__file__),
                      Path(__file__).with_name("game.py"), Path(model.bank.__file__),
                      Path(model.spectrum.__file__), Path(model.propagate.__file__),
                      Path(panel.__file__), Path(model.spectrum.dispersion.__file__)]})
    (run/"seal.json").write_text(json.dumps(seal, indent=2, sort_keys=True)+"\n")
    return hashfile(run/"seal.json")


def assess(p, raw, pub, seal):
    if hashfile(p) != seal["files"][p.name] or hashfile(pub) != seal["inputs"][p.name]:
        raise ValueError("changed archive")
    with np.load(p, allow_pickle=False) as stored, np.load(raw) as source, np.load(pub) as q:
        if not np.array_equal(source["x"][:, :, panel.MASK], q["readings"]):
            raise ValueError("unpaired inputs")
        return (source["y"].astype(float), source["group"].tolist(),
                {k:stored[k] for k in stored.files if k not in ("sd", "log")},
                json.loads(str(stored["log"])), stored["sd"].flatten())


def mse(x):
    return (x.reshape(len(x), -1)**2).mean(1)


def labels(t, ids):
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate trajectories")
    return _blocks(t, ids) if t=="RB" else np.arange(len(ids))


def paired(errors, groups, primary, controls):
    m = np.stack([errors[k] for k in [primary]+controls])
    count = len(np.unique(groups))
    draws = np.random.default_rng(8321).multinomial(count, np.full(count,1/count), 10000)
    weights = draws[:, groups]
    scores = weights @ m.T
    q = np.quantile(100*(1-scores[:, 0]/scores[:, 1:].min(1)), [.025,.975])
    choice = int(np.argmin(m[1:].mean(1)))
    return dict(control=controls[choice], gain=100*(1-m[0].mean()/m[choice+1].mean()),
                lo=float(q[0]), hi=float(q[1]))


def score(work, run, out, digest):
    if hashfile(run/"seal.json") != digest:
        raise ValueError("digest mismatch")
    seal = json.loads((run/"seal.json").read_bytes())
    rows, diagnostics, contrasts, seen = [], [], [], set()
    for h, (pub, raw) in PANELS.items():
        for t in panel.TASKS:
            name = t+".test.npz"
            path = work/raw/name
            pins = json.loads((Path("latent/results")/h/"seal.json").read_bytes())["sources"]
            if hashfile(path) != pins[name]:
                raise ValueError("raw target hash")
            y, ids, arms, log, sd = assess(run/(h+"_"+t+".npz"), path, work/pub/name, seal)
            groups = labels(t, ids)
            if any((t,g) in seen for g in ids):
                raise ValueError("reused holdout")
            seen.update((t,g) for g in ids)
            gt = model.split(y)
            for metric, project in (("field",lambda a:a), ("change",lambda a:model.split(a)[1])):
                target = project(y)
                errors = {}
                for a,v in arms.items():
                    z = project(v)
                    e = mse(z-target)
                    errors[a] = np.sqrt(e)
                    rows.append(dict(panel=h, task=t, metric=metric, arm=a, rmse=errors[a].mean(),
                                     skill_vs_zero=1-e.mean()/mse(target).mean()))
                for title, refs in (("anchor", ["Trace"]),
                                    ("controls", ["Trace","TraceOff","DriftOff","Unshrunk",
                                                  "NoChange","Spectrum","Transport"]),
                                    ("ablation", ["Center","MeanLaw","Single","LikelihoodOnly"])):
                    contrasts.append(dict(panel=h, task=t, metric=metric, comparison=title,
                                          **paired(errors, groups, "Robust", refs)))
            for j, key in enumerate(("mid","delta")):
                def values(k):
                    return np.array([item[key][k] for item in log], float)
                radius = values("radius2") * sd**2
                miss = mse(model.split(arms["Center"])[j]-gt[j])
                realized = mse(model.split(arms["Trace"])[j]-gt[j])-mse(model.split(arms["Robust"])[j]-gt[j])
                gain = values("guaranteed_gain")*sd**2
                diagnostics.append(dict(panel=h, task=t, component=key,
                    conflict=values("conflict").mean(), fallback=values("fallback").mean(),
                    nonzero=(values("movement")>1.e-12).mean(), max_gap=values("gap").max(),
                    hull_ball_hit=(miss<=radius+1.e-12).mean(),
                    bound_violated=(realized+1.e-10*sd**2<gain).mean(),
                    mean_conditional_gain=gain.mean(), realized_mse_gain=realized.mean()))
    out.mkdir(parents=True, exist_ok=True)
    dump(out/"errors.csv", rows)
    dump(out/"contrasts.csv", contrasts)
    dump(out/"support.csv", diagnostics)
    (out/"replay.json").write_text(json.dumps(dict(digest=digest, trajectories=len(seen),
        code=seal["code"], inputs=seal["inputs"]), indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("work","run","out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    pin = forecast(a.work, a.run)
    print(pin, flush=True)
    score(a.work, a.run, a.out, pin)
