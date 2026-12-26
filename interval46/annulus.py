"""Collect the four missing arcs around the original H44 exclusion zone."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from design43 import records as R
from alias44 import isobel as I,curate

RING=tuple((x,y)for x in range(4,16)for y in range(4,16)
           if max(abs(2*x-19),abs(2*y-19))==11)
assert len(RING)==44


def complete(source,root,workers=3):
    base=source/"isobel"
    dest=root/"isobel"
    dest.mkdir(exist_ok=True,parents=True)
    prev=R.read(base/"manifest.json")
    assert R.pin(prev)==curate.PINS["isobel"]
    members=I.inventory(base)
    needed=[(i,s,x,y)for i in range(4)for s in (1,2)
            for x,y in RING if (x,y)not in I.geometry()[1]]
    assert len(set(needed))==224 and all(p in members for p in needed)
    tags={}
    with ThreadPoolExecutor(workers)as pool:
        requests={pool.submit(I.acquire,dest,members[p],p):p for p in
                  sorted(needed,key=lambda k:members[k].header_offset)}
        for j,item in enumerate(as_completed(requests),1):
            tags[I.key(requests[item])]=item.result()
            if j%16==0:print("arc",j,flush=True)
    meta=dict(original=R.pin(prev),extension=tags)
    R.put(dest/"added.json",R.encode(meta))
    print("verified",R.pin(meta),flush=True)
