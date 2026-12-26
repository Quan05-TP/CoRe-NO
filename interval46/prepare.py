"""Prepare the field packets after source verification. Exit once all exist."""
from pathlib import Path
import sys,time
from . import observations as O
from design43 import records as R


def ready(home,key):
    dirs=dict(Solar=["Solar"],Plate=list(O.A.PLATE),Room=[f"room{i}"for i in range(1,5)])[key]
    return all((home/"measured46"/d/"checks.json").exists()for d in dirs)


def build(home,keys,limit=7800):
    t=time.monotonic()
    remaining=list(keys)
    while remaining:
        if time.monotonic()-t>limit:raise TimeoutError(remaining)
        for g in list(remaining):
            if not ready(home,g):continue
            doc=O.create(home,g)
            print("ready",g,R.pin(doc),flush=True)
            remaining.remove(g)
        if remaining:time.sleep(15.)
    print("prepared",keys,flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]).resolve(),sys.argv[2:])
