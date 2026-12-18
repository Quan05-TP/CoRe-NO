"""Diagnostic only. Compare six-second fits under the same prior and reversed time."""
import numpy as np
from pathlib import Path
import sys

from chronos import report
from evolve import review,panel
from . import summary,worker


def evaluate(raw,public,folder,output):
    pin=summary.sensitivity(raw,public,folder)
    print("seal",pin,flush=True)
    stamp,receipt,groups,values=review._score(raw,folder/"time",panel.TASKS,summary.NET,panel.SEEDS,pin)
    names=[a for a in worker.ARMS if a!="Phase"]
    configs={"Phase":{"others":names,"baseline":["FNO","ConvGRU","UNet"],"bag":["Bag"]}}
    rows=review._rows(stamp,groups,values,configs,10000)["Phase"]
    if not output.exists():
        report._csv(output,rows)
    return stamp,groups,values


def compare(raw,public,prior,reverse):
    s,g,v=evaluate(raw,public,prior,prior/"matched.csv")
    if reverse is None:
        return
    sr,gr,vr=evaluate(raw,public,reverse,reverse/"matched.csv")
    assert s["arms"]==sr["arms"] and g==gr and s["sources"]==sr["sources"]
    j=s["arms"].index("Phase")
    arrays={k:np.stack((v[k][j],vr[k][j])) for k in v}
    rows=review._rows(dict(arms=["Ordered","Reverse"],seeds=s["seeds"]),g,arrays,
                      {"Ordered":{"retrained":["Reverse"]}},10000)["Ordered"]
    path=reverse/"direction.csv"
    if not path.exists():
        report._csv(path,rows)


if __name__=="__main__":
    compare(*(Path(q) for q in sys.argv[1:]),*([None] if len(sys.argv)==4 else []))
