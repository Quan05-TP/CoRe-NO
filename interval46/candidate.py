"""Queue the ablations and the primary response on each slot independently."""
import sys,os,time
from pathlib import Path
from design43 import records as R
from . import geometry as G,deploy as D,finish as F,transport as T

FINISH="d448ff85892587c2a48fcba4ba394dd8c683d58a55b425091dc0a59a25cc7097"


def ready(home,slot):
    import fcntl
    lock=(home/f"end46{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    ref=home/("job"+FINISH[:10])/f"complete{slot}.json"
    m=R.read(ref)
    assert m["code"]==FINISH and m["slot"]==slot
    return lock


def order(slot):
    v=[]
    for j,k in enumerate(T.NAMES):
        for i in range(3):
            v.append((k,G.LAYOUTS[(slot+j+i)%3]))
    return v


def run(home,code,slot):
    D.pinned(code)
    D.worker(home,code,slot,order(slot),T.Reader,ready,home/("job"+F.BASE[:10]))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
