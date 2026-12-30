"""Fresh paired clocks. All networks see exactly one common source and layout draw."""
from pathlib import Path
import sys,torch
from reach53.frontier_train import restore
from reach53.budget import configure
from . import fit, transport65, atlas62, solver
from .fit import SEEDS,TICKS
from reach53 import archive as ar

BASE="comparison65a"
FRESH="reader65a"
H53=fit.CONTROL
H60=("NoAnchor","Resolve")
H62=("Witness","OnlyBase","ExactH53","Recenter")
REFERENCE=H53+H60+H62
original=fit.model


def factory(name):
    if name in H62:return atlas62.make(name)
    if name in REFERENCE:return original(name)
    from .select65 import operator
    return operator(name)


def stage(home,name):
    return home/(BASE if name in REFERENCE else FRESH)


def get(home,slot,name,tick):
    doc,p=fit.check(stage(home,name),slot,name)
    return restore(factory(name),p,tick),doc


def verify(home,slot,k,ref="Gradient"):
    baseline,_=fit.check(home/BASE,slot,ref)
    current,_=fit.check(stage(home,k),slot,k)
    for field in ("source","actions"):assert current[field]==baseline[field]
    for field in ("seed","batch","draw","lr","steps","limit","ema","check","weight"):
        assert baseline["stats"][field]==current["stats"][field]
    return current


def run(home,dest,slot,methods):
    configure()
    assert torch.cuda.device_count()==1
    if dest.name==BASE:transport65.produce(home,slot)
    fit.prepare=transport65.prepare
    fit.model=factory
    fit.run(home,dest,slot,methods)
    # Gradient always belongs to comparison65a. The first item of the
    # fresh family exists only in reader65a and cannot be its own control.
    for k in methods:verify(home,slot,k)
    print("verified",slot,len(methods),flush=True)


if __name__=="__main__":
    dst,idx,home=sys.argv[1:]
    if dst==BASE:names=REFERENCE
    else:
        assert dst==FRESH
        from .select65 import TRAIN
        names=TRAIN
    run(Path(home),Path(dst),int(idx),names)
