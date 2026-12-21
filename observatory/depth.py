"""Export per-ring results, center errors by seed and deployment cost after scoring."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from . import inputs, score, seal, stats
from .inputs import sha


def rings():
    i,j = np.indices((10,10))
    d = np.minimum.reduce([i,j,9-i,9-j]).ravel()
    return tuple(np.flatnonzero(d==k) for k in range(5))


def depths(p,y):
    err = p-y
    de = err[:,:,1]-err[:,:,0]
    change = y[:,1]-y[:,0]
    for k,ids in enumerate(rings(),1):
        true = change[:,ids]
        diff = de[:,:,ids]
        motion = true+diff
        yield dict(depth=k,n=len(ids),change=score.rms(diff).mean(),
                   field=score.rms(err[:,:,:,ids]).mean(),
                   skill_pct=100*(1-np.mean(diff**2)/np.mean(true**2)),
                   rms_ratio=np.sqrt(np.mean(motion**2)/np.mean(true**2)))


def read_table(p):
    with p.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def run(root,report,dest,pin):
    audit = json.loads((report/"audit.json").read_bytes())
    if pin!=audit["pin"] or any(Path(k).name!=k or sha(report/k)!=v for k,v in audit["files"].items()):
        raise ValueError("primary report changed")
    seal.check(root,pin)
    index = json.loads(seal.INDEX.read_bytes())
    if not sha(root/"labels"/"manifest.json")==index["manifests"]["labels"]==audit["labels"]:
        raise ValueError("labels")
    manifest = json.loads((root/"labels"/"manifest.json").read_bytes())
    summary = {(r["task"],r["layout"],r["name"]):float(r["change_center"])
               for r in read_table(report/"errors.csv")}
    radii, all_names, times, costs = [], {}, [], []
    for t in inputs.TASKS:
        f = root/"labels"/f"{t}.test.npz"
        if sha(f)!=manifest[f.name]["sha256"]:
            raise ValueError(f)
        labels = score.read(f)
        if labels["group"].tolist()!=index["selection"][t]["group"]:
            raise ValueError("order")
        y = labels["y"].astype("f8")
        for layout in inputs.LAYOUTS:
            stem = t+"."+layout
            cpu = json.loads((root/"analytic"/(stem+".json")).read_bytes())
            costs.append(dict(task=t,layout=layout,wall_s=cpu["all_seconds"],
                              **{k:r["wall"] for k,r in cpu.items() if isinstance(r,dict)}))
            paths = [root/"pred"/(stem+f".{s}.npz") for s in range(8)]
            pred = score.stack([score.read(p) for p in paths])
            for s,path in enumerate(paths):
                arms = json.loads(path.with_suffix(".json").read_bytes())["arms"]
                for k,r in arms.items():
                    if "seconds" in r:
                        times.append(dict(task=t,layout=layout,arm=k,seed=s,
                                          selected=int(r["selected"]),seconds=r["seconds"]))
            analytic = score.read(root/"analytic"/(stem+".npz"))
            pred.update({k:np.broadcast_to(v,(8,64,2,100)) for k,v in analytic.items()})
            for k,v in pred.items():
                a = score.evaluate(v,y)["change_center"]
                np.testing.assert_allclose(a.mean(),summary[t,layout,k],rtol=1.e-11,atol=1.e-14)
                all_names[stem+"."+k] = a
                radii.extend(dict(task=t,layout=layout,arm=k,**r) for r in depths(v,y))
    if len(all_names)!=696 or len(radii)!=3480:
        raise ValueError("wrong count")
    dest.mkdir(exist_ok=False,parents=True)
    center = dest/"center.npz"
    np.savez_compressed(center,**all_names)
    files = {center.name:sha(center)}
    for name,rows in dict(depth=radii,analytic_cost=costs,inference=times).items():
        path = dest/(name+".csv")
        score.table(path,rows)
        files[path.name] = sha(path)
    doc = dict(primary=pin,scoring=sha(__file__),files=files)
    (dest/"audit.json").write_text(json.dumps(doc,indent=2,sort_keys=True))
    print(doc)


def verify(report,dest):
    doc = json.loads((dest/"audit.json").read_bytes())
    audit = json.loads((report/"audit.json").read_bytes())
    if doc["primary"]!=audit["pin"] or any(Path(k).name!=k or sha(dest/k)!=v for k,v in doc["files"].items()):
        raise ValueError("archive changed")
    idx = json.loads(seal.INDEX.read_bytes())["selection"]
    rows = read_table(report/"contrasts.csv")
    with np.load(dest/"center.npz",allow_pickle=False) as f:
        if len(f.files)!=696:
            raise ValueError("center count")
        data = {t:{l:{} for l in inputs.LAYOUTS} for t in inputs.TASKS}
        for k in f.files:
            t,l,a = k.split(".")
            data[t][l][a] = {"change_center":f[k]}
    n = 0
    for row in rows:
        if row["metric"]!="change_center":
            continue
        t,l,a,b = [row[k] for k in ("task","layout","arm","comparison")]
        controls = score.controls(data[t],l,a,b,"change_center")
        comp = stats.contrast(data[t][l][a]["change_center"],controls,idx[t]["block"])
        for k,v in comp.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                np.testing.assert_allclose(float(row[k]),v,rtol=1.e-8,atol=1.e-8)
            elif str(v)!=row[k]:
                raise ValueError((t,l,a,b,k))
        n+=1
    print("Recomputed",n,"paired center contrasts from 696 seed-by-trajectory arrays.")


if __name__=="__main__":
    if sys.argv[1]=="verify":
        verify(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        run(*(Path(p) for p in sys.argv[1:4]),sys.argv[4])
