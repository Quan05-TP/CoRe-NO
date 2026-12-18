"""Reproduce the candidate generation and identification decomposition in README."""
import csv
from pathlib import Path
from statistics import mean
from .verify import read, verify

ROOT = Path(__file__).parent/"results"


def decomposition():
    hist = read(ROOT/"hull.csv")
    swap = read(ROOT/"swap.csv")
    dist = read(ROOT/"distribution.csv")
    errors = read(ROOT/"errors.csv")
    def gain(loss,ref):
        return 100*(1-loss/ref)
    for t in dict.fromkeys(r["task"] for r in errors):
        for m in ("field","change"):
            a = "PlusBranch"
            def values(rows,key,kind):
                part = [r for r in rows if (r["task"],r["metric"],r["arm"],r["kind"])==(t,m,a,kind)]
                if len(part)!=8 or {int(r["seed"]) for r in part}!=set(range(8)):
                    raise ValueError("missing or duplicated seed")
                return mean(float(r[key]) for r in part)
            def stat(name,key):
                row, = (r for r in dist if r["task"]==t and r["arm"]==name)
                return float(row[m+"_"+key])
            def err(name):
                row, = (r for r in errors if r["task"]==t and r["arm"]==name)
                return float(row[m])
            ref = err("Trace")
            own = values(swap,"own","Selected")
            if abs(own-err(a))>1.e-10 or abs(own-stat(a,"point_rmse"))>1.e-10:
                raise ValueError("selected predictions do not match")
            row = dict(task=t,metric=m,actual=gain(own,ref),single=gain(stat(a,"oracle_rmse"),ref),
                       own_vs_swap=gain(own,values(swap,"swapped","Selected")),
                       own_vs_uniform=stat(a,"weight_gain_pct"),
                       energy_vs_initial=gain(stat(a,"energy"),stat(a+"Initial","energy")),
                       coverage90_pct=100*stat(a,"coverage90"))
            for k in ("Selected","Initial","Updated"):
                lo = gain(values(hist,"upper",k),ref)
                hi = gain(values(hist,"lower",k),ref)
                if hi < lo-1.e-9 or hi-lo>0.001:
                    raise ValueError("loose convex bound")
                row[k+"_gain_lower"] = lo
                row[k+"_gain_upper"] = hi
            yield row


if __name__=="__main__":
    verify(ROOT)
    rows=list(decomposition())
    with (ROOT/"decomposition.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Checked",len(rows),"endpoint decompositions")
