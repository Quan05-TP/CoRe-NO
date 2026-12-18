"""Pair noninitial interior errors with noninitial exterior prediction diagnostics."""
import sys
from pathlib import Path
import numpy as np
from . import score,infer


def run(b,out,pin):
    if score.seal(b)!=pin:
        raise ValueError("wrong prediction archive")
    rows=[]
    for t in infer.TASKS:
        predictions,_=score.read(b,t)
        ids,y,_=score.truth(b,t)
        for a in infer.PRIMARY+("SpectralProbe","Hold"):
            bname=a+"Updated" if a in infer.PRIMARY else a
            err,_=score.errors(predictions[bname],y)
            rows.extend(dict(task=t,group=g,arm=a,seed=s,index=j,change_center=err["change_center"][s,j])
                        for s in range(8) for j,g in enumerate(ids))
    score.table(out,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
