"""Freeze inference inventory without opening any test responses."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from . import infer,train,inputs,scale
from .inputs import sha,fold,TASKS,FOLDS,LAYOUTS

ANALYTIC=("Mean","HistoryMean","Harmonic","Ridge","KRR","AKR","GP","DMD",
          "SpectralProbe","SpectralPrior","SpectralFlat","Cone","ConeLocal","ConeGlobal","Trace","Hold")
RISK=("modal_center","modal_field","constant_center","constant_field","used_update",
      "trained_motion_unresolved","trained_noise_gain","trained_spread","trained_gate","trained_mismatch")
INDEX=Path(__file__).with_name("ranges.json")


def expected(t,where):
    models={infer.label(j) for j in infer.jobs(t,where)}
    checks={name+"Updated" for name in models if name.startswith("full")}
    if where=="H9":
        for cap in scale.CAPS:
            for arm in scale.ARMS:
                label=f"H9{arm}{cap}"
                models.add(label)
                checks.add(label+"Updated")
        models.update(["DelayRoute","Mixer"])
    return models,checks|{"Reversed"}


def verify_file(p,names,shape=(64,2,100)):
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!=set(names):
            raise ValueError((str(p),set(names)^set(z.files)))
        for key in names:
            a=z[key]
            if shape is not None and a.shape!=shape or not np.isfinite(a).all():
                raise ValueError((p,key,a.shape))


def records(root):
    # Each fit appears exactly once. Maze reuses Acoustic models.
    jobs=[(j,s,root/"models"/(train.key(j,s)+".pt")) for j in train.plan() for s in range(8)]
    for cap in scale.CAPS:
        for task in FOLDS:
            for arm in scale.ARMS:
                for s in range(8):
                    jobs.append(((task,"Legacy",arm,cap,9216),s,root/f"scale{cap}"/f"{task}.{arm}.{s}.pt"))
    if len(jobs)!=1200 or len(set(p for _,_,p in jobs))!=1200:
        raise ValueError("missing fits")
    for job,s,path in jobs:
        t,where,name,cap,n=job
        info=json.loads(path.with_suffix(".json").read_bytes())
        if not (info["arm"]==name and info["seed"]==s and info["cap_seconds"]==cap
                and 0<info["seconds"]<=cap and len(info["checks"])==8
                and info["batch"]==64 and "A800" in info["device"]):
            raise ValueError(path)
        if where!="Legacy" and info["job"]!=list(job):
            raise ValueError(job)
        yield dict(fold=t,layout=where,name=name,cap=cap,training_rows=n,seed=s,
                   steps=info["steps"],selected_step=info["selected_step"],
                   best_step=info["best_step"],seconds=info["seconds"],
                   wall=info.get("elapsed",info.get("wall_with_zero")),
                   attempted=info["attempted_seconds"],params=info.get("trainable",info.get("params")),
                   prior=info.get("prior_loss",info["validation"][0]),
                   best=info.get("best_rmse",info.get("best_updated_joint")),
                   sha256=info["sha256"])


def inventory(root):
    hashes={}
    def record(path):
        digest=sha(path)
        hashes[str(path.relative_to(root)).replace(chr(92),"/")]=digest
        return digest
    index=json.loads(INDEX.read_bytes())
    for stage in ["source","queries"]:
        m=root/stage/"manifest.json"
        if record(m)!=index["manifests"][stage]:
            raise ValueError(stage)
        for f,meta in json.loads(m.read_bytes()).items():
            if sha(m.parent/f)!=meta["sha256"]:
                raise ValueError(f)
    record(root/"selection.json")
    for t in FOLDS:
        record(root/"layouts"/(t+".json"))
    for t in TASKS:
        for where in LAYOUTS:
            key=f"{t}.{where}"
            p=root/"analytic"/(key+".npz")
            verify_file(p,ANALYTIC)
            record(p)
            record(p.with_suffix(".json"))
            trace=root/"trace"/p.name
            verify_file(trace,("ratios","scale"),None)
            record(trace)
            testpin=sha(root/"test"/p.name)
            models,checks=expected(t,where)
            for s in range(8):
                path=root/"pred"/f"{key}.{s}.npz"
                risk=root/"risk"/path.name
                meta=json.loads(path.with_suffix(".json").read_bytes())
                if (record(path)!=meta["pin"] or record(risk)!=meta["risk"] or testpin!=meta["input"]
                    or set(meta["arms"])!=models):
                    raise ValueError("bad inference manifest "+str(path))
                record(path.with_suffix(".json"))
                verify_file(path,models|checks)
                verify_file(risk,RISK,None)
                for job in infer.jobs(t,where):
                    r=root/"models"/(train.key(job,s)+".json")
                    if json.loads(r.read_bytes())["sha256"]!=meta["arms"][infer.label(job)]["weight"]:
                        raise ValueError("weight mismatch")
    table=list(records(root))
    p=root/"compute.csv"
    with open(p.with_suffix(".tmp"),"w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    p.with_suffix(".tmp").replace(p)
    record(p)
    return hashes


def freeze(root):
    p=root/"seal.json"
    pins=inventory(root)
    if p.exists():
        if json.loads(p.read_bytes())!=pins:
            raise ValueError("predictions changed since freeze")
    else:
        with p.open("x") as f:
            json.dump(pins,f,sort_keys=True,indent=2)
    return sha(p)


def check(root,pin):
    p=root/"seal.json"
    if sha(p)!=pin:
        raise ValueError("wrong prediction seal")
    entries=json.loads(p.read_bytes())
    if len(entries)!=655:
        raise ValueError(("inventory",len(entries)))
    for file,digest in entries.items():
        if Path(file).is_absolute() or ".." in Path(file).parts or sha(root/file)!=digest:
            raise ValueError(file)
    return entries


if __name__=="__main__":
    root=Path(sys.argv[1])
    pin=freeze(root)
    check(root,pin)
    print(pin,flush=True)
