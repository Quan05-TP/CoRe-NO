"""Score only after independent verification of the main and allocation manifests."""
import argparse
import csv
import json
import os
from pathlib import Path
from io import BytesIO
from hashlib import sha256

if __name__=="__main__":
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from . import allocation as a, stats, verify_results as verify

METRICS = ("change_center","change","field_center","field")


def allocation_check(root,pin):
    folder = root/"allocation"
    if not verify.valid_digest(pin) or a.sha(folder/"seal.json")!=pin:
        raise ValueError("allocation seal")
    sealed = verify.read_json(folder/"seal.json")
    if set(sealed)!=a.names() or any(a.sha(folder/k)!=v for k,v in sealed.items()):
        raise ValueError("changed allocation inventory")
    if (folder/"protocol.json").read_bytes()!=a.canon(a.specification(root)):
        raise ValueError("changed allocation protocol or inputs")
    selected = verify.read_json(folder/"selection.json")
    names = {f"{t}.{tag}.{d}.{arm}" for t in a.FOLDS for tag in a.LAYOUTS
             for d in a.DESIGNS for arm in ("Ridge","KRR")}
    if set(selected)!=names:
        raise ValueError("selection inventory")
    for name,item in selected.items():
        loss = [r["loss"] for r in item["candidates"]]
        if (len(loss)!=(4 if name.endswith("Ridge") else 12) or not np.isfinite(loss).all()
                or min(loss)<0 or item["selected"]!=int(np.argmin(loss))):
            raise ValueError("source-only choice "+name)
    return sealed


def check(root,main_report,pin,main_pin=None):
    main = verify.read_json(main_report/"audit.json")
    if not (main_report/"seal.pin").is_file() and main_pin is None:
        main_pin = main["pin"]
    _,selection,validated = verify.read_export(main_report,main_pin)
    sealed = allocation_check(root,pin)
    main_files = verify.read_json(main_report/"seal.json")
    lock = verify.read_json(root/"allocation"/"protocol.json")["files"]
    for k in ("source/manifest.json","queries/manifest.json",*("layouts/"+t+".json" for t in a.FOLDS)):
        if lock[k]!=main_files[k]:
            raise ValueError("allocation inputs differ from main "+k)
    if validated!=main["pin"]:
        raise ValueError("different main seal")
    return main,selection,sealed


def unpack(path,pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("content changed "+path.name)
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def signed(x):
    return x[:,1]-x[:,0]


def rms(x):
    return np.sqrt((x.reshape(len(x),-1)**2).mean(1))


def metrics(pred,y):
    if (pred.shape!=y.shape or y.shape!=(64,2,100)
            or not np.isfinite(pred).all() or not np.isfinite(y).all()):
        raise ValueError("invalid forecast or reference")
    e = pred-y
    d = signed(e)
    err = dict(change_center=rms(d[:,a.CENTER]),change=rms(d),
               field_center=rms(e[:,:,a.CENTER]),field=rms(e))
    target = signed(y)[:,a.CENTER]
    score = 100.*(1.-(d[:,a.CENTER]**2).mean()/(target**2).mean())
    if not np.isfinite(score):
        raise ValueError("undefined center skill")
    return err,float(score)


def comparisons():
    for arm in a.ARMS[:-1]:
        for layout in a.LAYOUTS:
            for first,second in (("25x3","15x5"),("25x3","15x3"),("15x5","15x3")):
                yield arm,layout+"."+first,layout+"."+second
        for design in a.DESIGNS:
            yield arm,"Shift."+design,"H9."+design


def intervals(data,blocks,draws=10000):
    comparisons_out,macros = [],[]
    for arm,first,second in comparisons():
        for metric in METRICS:
            panels = {}
            for task in a.TASKS:
                p = data[task,first,arm][metric]
                ref = data[task,second,arm][metric]
                controls = {second:np.broadcast_to(ref,(8,len(ref)))}
                panels[task] = (np.broadcast_to(p,(8,len(p))),controls,blocks[task])
                row = stats.contrast(*panels[task],draws=draws)
                # Deterministic models have no independent training-seed uncertainty.
                comparisons_out.append(dict(task=task,arm=arm,metric=metric,design=first,
                    control=second,error=row["error"],control_error=row["control_error"],
                    gain_pct=row["gain_pct"],n=row["n"],blocks=row["blocks"],draws=draws,
                    wins=int(np.sum(p<ref)),ties=int(np.sum(p==ref)),
                    lo95=row["lo95"],hi95=row["hi95"],
                    block_lo95=row["block_lo95"],block_hi95=row["block_hi95"]))
            for kind,row in stats.macro(panels,draws=draws).items():
                macros.append(dict(weights=kind,arm=arm,metric=metric,design=first,
                    control=second,gain_pct=row["gain_pct"],draws=draws,
                    lo95=row["lo95"],hi95=row["hi95"],
                    block_lo95=row["block_lo95"],block_hi95=row["block_hi95"]))
    return comparisons_out,macros


def score(root,main_report,output,pin,main_pin=None):
    if output.exists():
        raise ValueError("expected empty output destination")
    main,selection,sealed = check(root,main_report,pin,main_pin)
    # The first access to the response archive follows BOTH seal checks.
    manifest = root/"labels"/"manifest.json"
    index = verify.read_json(a.INDEX)
    if not a.sha(manifest)==main["labels"]==index["manifests"]["labels"]:
        raise ValueError("response manifest")
    files = verify.read_json(manifest)
    errors,individual,data,blocks = [],[],{},{}
    for task in a.TASKS:
        name = task+".test.npz"
        answers = unpack(root/"labels"/name,files[name]["sha256"])
        groups = selection[task]["group"]
        if set(answers)!={"y","group"} or answers["group"].tolist()!=groups:
            raise ValueError("different response order")
        y = answers["y"].astype("f8")
        blocks[task] = selection[task]["block"]
        for layout in a.LAYOUTS:
            for design in a.DESIGNS:
                tag = layout+"."+design
                name = f"{task}.{tag}.npz"
                pred = unpack(root/"allocation"/name,sealed[name])
                if set(pred)!=set(a.ARMS) or np.any(signed(pred["Hold"])):
                    raise ValueError("forecast set")
                for arm in a.ARMS:
                    err,skill = metrics(pred[arm],y)
                    data[task,tag,arm] = err
                    errors.append(dict(task=task,design=tag,arm=arm,skill_pct=skill,
                                       **{k:x.mean() for k,x in err.items()}))
                    individual.extend(dict(task=task,design=tag,arm=arm,group=g,
                                           **{k:x[i] for k,x in err.items()})
                                      for i,g in enumerate(groups))
    contrasts,macros = intervals(data,blocks)
    rows = dict(errors=errors,trajectories=individual,contrasts=contrasts,macro=macros)
    counts = {k:len(v) for k,v in rows.items()}
    if counts!=dict(errors=96,trajectories=6144,contrasts=432,macro=216):
        raise ValueError("wrong score counts")
    output.mkdir(parents=True,exist_ok=False)
    hashes = {}
    for table,values in rows.items():
        path = output/(table+".csv")
        with path.open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=values[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
        hashes[path.name] = a.sha(path)
    for name in ("protocol.json","selection.json","seal.json"):
        a.put(output/name,(root/"allocation"/name).read_bytes())
        hashes[name] = a.sha(output/name)
    audit = dict(primary=main["pin"],allocation=pin,labels=main["labels"],files=hashes,
                 rows=counts,statistics=a.sha(stats.__file__),scoring=a.sha(__file__))
    a.put(output/"audit.json",a.canon(audit))
    print(json.dumps(audit,sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("main_report",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("pin")
    parser.add_argument("--main-pin")
    score(**vars(parser.parse_args()))
