"""Reader fit. Replay H60 source batches exactly and verify old hashes."""
from pathlib import Path
import sys,torch
from . import fit
from .atlas62 import make,ARMS,PRIMARY
from .innovation import library
from .registry import ar,CTRL,TICKS
from reach53.budget import configure,purge
from reach53.frontier_train import restore

DEST="reader62a"


def factory(name):
    library.cache_clear()
    return make(name)


def load(home,slot,name,tick):
    meta,p=fit.check(home/DEST,slot,name)
    return restore(make(name),p,tick),meta


def verify(home,slot,k):
    ref,_=fit.check(home/CTRL,slot,"Gradient")
    meta,p=fit.check(home/DEST,slot,k)
    for key in ("source","actions"):assert ref[key]==meta[key]
    for key in ("seed","batch","draw","lr","steps","limit","ema","check"):
        assert ref["stats"][key]==meta["stats"][key]
    return meta


def run(home,dest,slot,names):
    configure()
    assert torch.cuda.device_count()==1
    assert all(k in ARMS for k in names)
    # Only the local factory changes, preserving schedule and optimizer.
    fit.model=factory
    fit.run(home,dest,slot,names)
    for k in names:verify(home,slot,k)
    print("verified",slot,len(names),flush=True)


if __name__=="__main__":
    job,slot,home,family=sys.argv[1:]
    assert job==DEST
    names=ARMS if family=="all" else tuple(family.split(","))
    run(Path(home),Path(job),int(slot),names)
