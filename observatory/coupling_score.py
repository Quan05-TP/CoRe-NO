"""Compare paired modal transitions on exactly the same observations."""
from pathlib import Path
import json
import sys
import numpy as np
from . import inputs, train, early, early_score, coupling, seal, score, stats
from .inputs import sha


def check(root, digest):
    dest = root/"coupling"
    p = dest/"seal.json"
    if sha(p) != digest:
        raise ValueError("coupling seal")
    rows = json.loads(p.read_bytes())
    expected = {"protocol.json"}
    for t,l,s,a in coupling.cases():
        expected.update(f"{t}.{l}.{s}.{a}.{k}" for k in ("json","npz"))
    if set(rows) != expected or any(sha(dest/k) != v for k,v in rows.items()):
        raise ValueError("coupling inventory")
    if json.loads((dest/"protocol.json").read_bytes()) != coupling.contracts(root):
        raise ValueError("changed protocol")


def run(root, primary, output, digest, early_digest):
    check(root,digest)
    audit = early_score.check(root,primary,early_digest)
    meta = root/"labels"/"manifest.json"
    index = json.loads(seal.INDEX.read_bytes())
    if not sha(meta) == audit["labels"] == index["manifests"]["labels"]:
        raise ValueError("labels")
    errors, contrasts, macros, fits = [], [], [], []
    for t,l,s,a in coupling.cases():
        info = json.loads((root/"coupling"/f"{t}.{l}.{s}.{a}.json").read_bytes())
        if info["history"][0] != json.loads((root/"early"/f"{t}.{l}.{s}.full.json").read_bytes())["history"][0]:
            raise ValueError("source prior")
        fits.append(dict(fold=t,layout=l,seed=s,arm=a,seconds=info["seconds"],
                         selected=info["selected"],trainable=info["trainable"],
                         **{f"step{k}":v for k,v in zip((0,*early.STEPS),info["history"])}))
    for layout in train.MAIN:
        measures = {}
        for t in inputs.TASKS:
            f = root/"labels"/f"{t}.test.npz"
            if sha(f) != json.loads(meta.read_bytes())[f.name]["sha256"]:
                raise ValueError("target pin")
            label = score.read(f)
            if label["group"].tolist() != index["selection"][t]["group"]:
                raise ValueError("order")
            y = label["y"].astype("f8")
            rows = early_score.predictions(root,t,layout)
            p = {k:rows[k] for k in ("Prior","static","shrink")}
            for a in coupling.ARMS:
                pred = score.stack([score.read(root/"coupling"/f"{inputs.fold(t)}.{layout}.{s}.{a}.npz")
                                    for s in range(8)])
                if not np.array_equal(p["Prior"],pred[t+"_prior"]):
                    raise ValueError("prior mismatch")
                p[a],p[a+"_last"] = pred[t],pred[t+"_last"]
            measures[t] = {}
            for name,v in p.items():
                e = score.evaluate(v,y)
                measures[t][name] = e["change_center"]
                errors.append(dict(task=t,layout=layout,arm=name,**{k:r.mean() for k,r in e.items()},
                                   **score.energy(v,y)))
        for a,ref in (("coupled","block"),("coupled_last","block_last"),("coupled","Prior"),
                      ("block","Prior"),("coupled","simple"),("coupled_last","Prior"),("block_last","Prior")):
            controls = ("shrink","static") if ref=="simple" else (ref,)
            panels = {}
            for t in inputs.TASKS:
                e = measures[t]
                panels[t] = (e[a],{k:e[k] for k in controls},index["selection"][t]["block"])
                contrasts.append(dict(task=t,layout=layout,arm=a,comparison=ref,**stats.contrast(*panels[t])))
            for w,v in stats.macro(panels).items():
                macros.append(dict(weights=w,layout=layout,arm=a,comparison=ref,**v))
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name,rows in dict(errors=errors,contrasts=contrasts,macro=macros,curves=fits).items():
        p = output/(name+".csv")
        score.table(p,rows)
        files[p.name] = sha(p)
    for name in ("seal.json","protocol.json"):
        (output/name).write_bytes((root/"coupling"/name).read_bytes())
        files[name] = sha(output/name)
    doc = dict(primary=audit["pin"],early=early_digest,coupling=digest,scoring=sha(__file__),
               files=files,labels=sha(meta),statistics=sha(stats.__file__))
    (output/"audit.json").write_text(json.dumps(doc,sort_keys=True,indent=2))
    print(doc)


if __name__=="__main__":
    run(*(Path(a) for a in sys.argv[1:4]), *sys.argv[4:])
