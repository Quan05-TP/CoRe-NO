"""Export the H112 development ledger and numerical-check summaries only."""
from pathlib import Path
import sys,csv
import numpy as np
from . import pulse112 as r,opened80 as d
from .registry import ar,table
from .report69 import archive


def wrap(home,root):
    base=home/"pulse112a"
    def read(tag):
        return [row for k in range(6)for row in csv.DictReader(open(base/f"{tag}{k}.csv"))]
    rows=read("dev")
    shift=read("shift")
    panels={row["panel"]for row in rows}
    assert len(rows)==480 and len(panels)==12
    tags={(v["panel"],int(v["gap"]),v["arm"])for v in rows}
    assert tags=={(p,g,k)for p in panels for g in (4,14)for k in r.NAMES}
    for p in panels:
        for g in (14,4):
            f=base/f"{p}{g}.npz"
            record=ar.get(f.with_suffix(".json"))
            assert tuple(record["labels"])==r.NAMES and ar.stamp(f)==record["sha"]
            s=[v for v in shift if v["panel"]==p and int(v["gap"])==g]
            assert set(int(v["request"])for v in s)==set(range(len(s)))
            assert abs(sum(float(v["weight"])for v in s)-1.)<1.e-8
    mean=[]
    for g in (14,4):
        for k in r.NAMES:
            x=[u for u in rows if int(u["gap"])==g and u["arm"]==k]
            v=dict(gap=g,arm=k)
            for key in ("error","proxy"):
                v[key]=np.mean([float(u[key])for u in x])
            mean.append(v)
    for k,a in (("scores",rows),("shift",shift),("mean",mean)):
        table(root/(k+".csv"),a)
    ar.write(root/"geometry.csv",(home/"disk111a/geometry.csv").read_bytes())
    archive(home,root,["scores.csv","shift.csv","mean.csv","geometry.csv"],"pack112_")


if __name__=="__main__":
    job,path=sys.argv[1:]
    wrap(Path(path),Path(job))
