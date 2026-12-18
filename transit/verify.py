"""Validate published H9 files and compare all historical fits with the H8 receipts."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def verify(folder):
    package=Path(__file__).resolve().parent
    old=package.parent/"pathway"
    audit=json.loads((folder/"audit.json").read_bytes())
    for name,pin in {**audit["files"],"seal.json":audit["pin"]}.items():
        if digest(folder/name)!=pin:
            raise ValueError(name)
    for name,pin in audit["code"].items():
        if digest(package/name)!=pin:
            raise ValueError(name)
    if digest(package.parent/"candidate"/"stats.py")!=audit["stats"]:
        raise ValueError("bootstrap")
    def key(r):
        return (r["task"],r["name"],r["seed"])
    fits=read(folder/"compute.csv")
    historical=read(old/"results"/"compute.csv")
    index={key(r):r for r in fits}
    if len(index)!=len(fits) or len(index)!=3360 or len(historical)!=2616:
        raise ValueError("fit inventory")
    for r in historical:
        actual=index.pop(key(r))
        if any(actual[k]!=r[k] for k in ("sha256","seconds","steps","best_step","selected_step")):
            raise ValueError(key(r))
    if len(index)!=744 or any(not 0<float(r["seconds"])<=12 for r in index.values()):
        raise ValueError("training cap")
    ids=read(folder/"ids.csv")
    previous={r["raw_sha256"] for r in read(old/"results"/"ids.csv")}
    current={r["raw_sha256"] for r in ids}
    if len(current)!=len(ids) or len(current)!=256 or previous.intersection(current):
        raise ValueError("data")
    actual={(r["task"],r["arm"]):r for r in read(folder/"errors.csv")}
    if len(actual)!=744:
        raise ValueError("arm inventory")
    if len(audit["deployable"])!=169 or set(actual)!={(t,a) for t in ("Acoustic","RB","CFD","Maze") for a in audit["arms"]}:
        raise ValueError("arm names")
    probe=read(folder/"probe.csv")
    check={(r["task"],r["group"],r["arm"],r["seed"]) for r in probe}
    if len(probe)!=6144 or len(check)!=6144:
        raise ValueError("probe rows")
    if any(not (0<=float(r["confidence"])<=1.000001) or not (0<=float(r["relative_mse"])<float("inf")) for r in probe):
        raise ValueError("probe data")
    paired=read(folder/"paired.csv")
    trained=read(folder/"trained.csv")
    if len(paired)!=10240 or len(trained)!=6144:
        raise ValueError("missing noninitial predictions")
    lookup={(r["task"],r["arm"],r["index"],r["seed"]):r["group"] for r in paired}
    keys=set()
    for r in trained:
        t,a,i,s=[r[k] for k in ("task","arm","index","seed")]
        keys.add((t,lookup[t,a,i,s],a,s))
        fit=index["Acoustic" if t=="Maze" else t,a,s]
        if int(r["selected"])!=int(int(fit["selected_step"])>0):
            raise ValueError("selection")
    if keys!=check or len(lookup)!=10240:
        raise ValueError("probe pairing")
    for t,a in {(r["task"],r["arm"]) for r in paired}:
        part=[float(r["change_center"]) for r in paired if (r["task"],r["arm"])==(t,a)]
        k=a+"Updated" if a.endswith("Flow") else a
        if len(part)!=512 or abs(mean(part)-float(actual[t,k]["change_center"]))>1.e-9:
            raise ValueError(("noninitial errors",t,a))
    control=read(folder/"positive.csv")
    if len(control)!=102 or any(float(r["change_center"])>1.e-10 for r in control if r["arm"]=="KnownBasis"):
        raise ValueError("positive control")
    diagnostics=read(folder/"diagnostics.csv")
    if len(diagnostics)!=4*2*2*18:
        raise ValueError("diagnostic count")
    for r in diagnostics:
        delta=float(r["skill"])-float(r["reference_skill"])
        if abs(delta-float(r["incremental_skill"]))>1.e-8 or abs(
                delta-float(r["twice_alignment"])+float(r["correction_energy"]))>1.e-8:
            raise ValueError("decomposition")
        if r["stratum"]=="all" and r["area"]=="center":
            for col,metric in (("arm","skill"),("base","reference_skill")):
                err=actual[r["task"],r[col]]
                if abs(float(r[metric])-float(err["center_pooled_skill"]))>1.e-8:
                    raise ValueError("pooled motion")
    for row in read(folder/"contrasts.csv"):
        t,m,a,c=[row[k] for k in ("task","metric","primary","control")]
        if row["comparison"]=="full":
            best=min(float(actual[t,b][m]) for b in audit["deployable"] if a!=b)
            if abs(best-float(actual[t,c][m]))>1.e-9:
                raise ValueError(("control",t,m,a,c))
        gain=100*(1-float(actual[t,a][m])/float(actual[t,c][m]))
        if abs(gain-float(row["gain_pct"]))>1.e-7:
            raise ValueError((t,m,a,c))
    rows=read(folder/"trajectories.csv")
    for t,a in {(r["task"],r["arm"]) for r in rows}:
        part=[r for r in rows if (r["task"],r["arm"])==(t,a)]
        if len(part)!=64 or any(abs(mean(float(r[m]) for r in part)-float(actual[t,a][m]))>1.e-9
                                for m in ("field","change","field_center","change_center")):
            raise ValueError((t,a))
    print("Checked 744 new fits, 2616 archived fits, 256 windows and 744 error rows")


if __name__=="__main__":
    verify(Path(__file__).parent/"results")
