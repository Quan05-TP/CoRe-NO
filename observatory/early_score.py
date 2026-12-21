"""Score the supplementary early fits only after the primary audit exists."""
from pathlib import Path
import json
import sys
import numpy as np
from . import inputs, train, early, score, seal, stats
from .inputs import sha


def check(root, primary, digest):
    audit = json.loads((primary/"audit.json").read_bytes())
    if sha(primary/"seal.json") != audit["pin"] or len(json.loads((primary/"seal.json").read_bytes())) != 655:
        raise ValueError("primary seal")
    for k, v in audit["files"].items():
        if Path(k).name != k or sha(primary/k) != v:
            raise ValueError(k)
    source = root/"early"
    p = source/"seal.json"
    if sha(p) != digest:
        raise ValueError("early seal")
    entries = json.loads(p.read_bytes())
    names = {"protocol.json"}
    for t, layout, seed, arm in early.cases():
        names.update(f"{t}.{layout}.{seed}.{arm}.{e}" for e in ("json","npz"))
    if set(entries) != names or any(sha(source/k) != v for k,v in entries.items()):
        raise ValueError("early files")
    lock = json.loads((source/"protocol.json").read_bytes())
    main = json.loads((primary/"seal.json").read_bytes())
    if any(lock[k] != main[k] for k in set(lock).intersection(main)) or lock != early.contracts(root):
        raise ValueError("experiment inputs")
    return audit


def predictions(root, t, layout):
    res = {}
    for arm in early.ARMS:
        paths = [root/"early"/f"{inputs.fold(t)}.{layout}.{s}.{arm}.npz" for s in range(8)]
        a = score.stack([score.read(p) for p in paths])
        res[arm], res[arm+"_last"] = a[t], a[t+"_last"]
        if not np.array_equal(res.setdefault("Prior", a[t+"_prior"]), a[t+"_prior"]):
            raise ValueError("prior mismatch")
    return res


def score_all(root, primary, output, digest):
    audit = check(root, primary, digest)
    index = json.loads(seal.INDEX.read_bytes())
    manifest = root/"labels"/"manifest.json"
    if not sha(manifest) == audit["labels"] == index["manifests"]["labels"]:
        raise ValueError("label manifest")
    meta = json.loads(manifest.read_bytes())
    errors, contrasts, curves, macros = [], [], [], []
    for t, layout, seed, arm in early.cases():
        r = json.loads((root/"early"/f"{t}.{layout}.{seed}.{arm}.json").read_bytes())
        curves.append(dict(fold=t,layout=layout,arm=arm,seed=seed,selected=r["selected"],
                           seconds=r["seconds"],trainable=r["trainable"],
                           **{f"step{k}":v for k,v in zip((0,*early.STEPS),r["history"])}))
    things = [(a, "Prior", ["Prior"]) for a in early.ARMS]
    things.extend(("full", a, [a]) for a in ("shrink","gate","no_warp","static","full_last"))
    things.append(("full", "matched", ["FNO","ConvGRU"]))
    for layout in train.MAIN:
        data = {}
        for t in inputs.TASKS:
            f = root/"labels"/f"{t}.test.npz"
            if sha(f) != meta[f.name]["sha256"]:
                raise ValueError(f)
            sample = score.read(f)
            if sample["group"].tolist() != index["selection"][t]["group"]:
                raise ValueError("incorrect order")
            y = sample["y"].astype("f8")
            data[t] = {}
            for name, p in predictions(root,t,layout).items():
                err = score.evaluate(p,y)
                data[t][name] = err["change_center"]
                row = {k:v.mean() for k,v in err.items()}
                errors.append(dict(task=t,layout=layout,arm=name,**row,**score.energy(p,y)))
        for arm, ref, names in things:
            panels = {}
            for t in inputs.TASKS:
                panels[t] = (data[t][arm], {n:data[t][n] for n in names}, index["selection"][t]["block"])
                row = stats.contrast(*panels[t])
                contrasts.append(dict(task=t,layout=layout,arm=arm,comparison=ref,**row))
            for weights, row in stats.macro(panels).items():
                macros.append(dict(weights=weights,layout=layout,arm=arm,comparison=ref,**row))
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for k,v in dict(errors=errors,contrasts=contrasts,curves=curves,macro=macros).items():
        p = output/(k+".csv")
        score.table(p,v)
        files[p.name] = sha(p)
    for name in ("seal.json","protocol.json"):
        (output/name).write_bytes((root/"early"/name).read_bytes())
        files[name] = sha(output/name)
    summary = dict(primary=audit["pin"],early=digest,files=files,labels=sha(manifest),
                   scoring=sha(__file__),statistics=sha(stats.__file__))
    (output/"audit.json").write_text(json.dumps(summary,sort_keys=True,indent=2))
    print(summary)


if __name__ == "__main__":
    score_all(*(Path(a) for a in sys.argv[1:4]), sys.argv[4])
