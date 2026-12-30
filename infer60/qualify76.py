"""Compare both prespecified numerical references without opening observations."""
from pathlib import Path
import sys,numpy as np
import torch
from . import solve76 as n
from .registry import ar,checked,table,SLOTS
from .report69 import archive

OLD="1a890eaad0662d3d1a0334a36fab3934a114d46d9ba9e998bbe7a4dc6fbb801f"


def collect(home):
    a=checked(home/"checks76a/1/inventory.json",OLD)
    f=home/"checks76b/1/inventory.json"
    key=ar.stamp(f)
    b=n.inputs(home,1,key)
    rows=[]
    cnt=0
    for p in n.NAMES:
        for left,right in zip(a["summary"][p]["books"],b["summary"][p]["books"]):
            for x,y in zip(left["audit"],right["audit"]):
                assert all(x[v]==y[v]for v in ("system","case","width","interval","seed","mass","slot"))
                rows.append(dict(y,first_error=x["rel"],first_pass=int(n.accepted(x))))
            if left["files"]:
                assert left["files"]==right["files"]
                cnt+=1
    assert len(rows)==288
    out=home/"qualification76"
    table(out/"numerics.csv",rows)
    ar.put(out/"audit.json",dict(initial=OLD,rerun=key,unchanged_batches=cnt,
          initial_failures=sum(1-r["first_pass"]for r in rows),
          largest_initial=max(r["first_error"]for r in rows),largest_new=max(r["rel"]for r in rows)))
    archive(home,out,["numerics.csv","audit.json"],"qualification76_")
    print("numerics",cnt,sum(1-r["first_pass"]for r in rows),max(r["rel"]for r in rows),flush=True)


if __name__=="__main__":collect(Path(sys.argv[1]))
