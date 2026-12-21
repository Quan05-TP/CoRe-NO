"""Post-score pooled skill decomposition for a common nonnegative update multiplier."""
import csv
from pathlib import Path
import statistics
import sys
from .verify_results import read_export, TASKS, LAYOUTS


def upper(alignment,cost):
    """Best pooled skill increment on alpha in [0,1]. Inputs use baseline energy units."""
    if cost < 0 or (cost==0 and alignment!=0):
        raise ValueError("invalid correction")
    alpha = min(1.,max(0.,alignment/(2*cost))) if cost>0 else 0.
    return alpha,100*(alpha*alignment-alpha**2*cost)


def compute(data):
    rows = []
    for t in TASKS:
        for l in LAYOUTS:
            block = [r for r in data if r["task"]==t and r["layout"]==l]
            if len(block)!=8:
                raise ValueError("eight seeds")
            for name in ("all_updated","accepted_only"):
                active = [1 if name=="all_updated" else int(r["selected"]) for r in block]
                a,c = [statistics.fmean(u*float(r[k]) for u,r in zip(active,block))
                       for k in ("alignment","cost")]
                alpha,bound = upper(a,c)
                rows.append(dict(task=t,layout=l,pool=name,active=sum(active),
                                 alignment_pp=100*a,cost_pp=100*c,net_pp=100*(a-c),
                                 oracle_alpha=alpha,oracle_gain_pp=bound))
    return rows


if __name__=="__main__":
    root,dest = map(Path,sys.argv[1:3])
    records,_,_ = read_export(root)
    out = compute(records["diagnostics"])
    with dest.open("x",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=out[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
