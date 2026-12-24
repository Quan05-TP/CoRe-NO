"""Compact equal-seed descriptive diagnostics with an auditable grouping key."""
from pathlib import Path
from collections import defaultdict
import csv,sys
import numpy as np
from . import score_main as Q

METRICS = {
  "calibration": ("wins","forecast","brier","auc","ece"),
  "bins": ("n","correct","sum"),
  "phase": ("truth","energy","skill","alignment","coherence","relative","rotation","relativeMass",
            "centerRMSE","centerSkill"),
  "thermal": ("rmse","skill"),
  "select": ("wins","skill")}


def merge(path,stem,measures):
    con = defaultdict(list)
    for i in range(8):
        with (path/f"s{i}"/(stem+".csv")).open()as g:
            reader = csv.DictReader(g)
            keep = [k for k in reader.fieldnames if k!="seed" and k not in measures]
            for row in reader:
                if int(row["seed"])!=i:
                    raise ValueError("seed")
                key = tuple(row[k]for k in keep)
                con[key].append([float(row[k])for k in measures])
    output = []
    for key,v in con.items():
        if len(v)!=8:
            raise ValueError("missing seeds")
        z = np.asarray(v)
        counts = np.isfinite(z).sum(0)
        values = np.nansum(z,0)/counts.clip(1)
        values[counts==0] = np.nan
        row = dict(zip(keep,key))
        row.update(zip(measures,values))
        if stem=="calibration":
            row["defined"]=int(counts[measures.index("auc")])
        output.append(row)
    Q.table(path/(stem+".csv"),output)
    print(stem,len(output),flush=True)


def run(path):
    for name,measures in METRICS.items():
        merge(path,name,measures)
    with (path/"s0"/"routes.csv").open()as f:
        Q.table(path/"routes.csv",list(csv.DictReader(f)))


if __name__=="__main__":
    run(Path(sys.argv[1]))
