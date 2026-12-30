"""Preserve all H66 paired draws. Only new readers receive new fits."""
import sys
from pathlib import Path
import torch
from reach53.budget import configure
from reach53.frontier_train import restore
from . import fit,match66,select66,select67,transport65

FRESH="reader67a"
H53=match66.H53
REFERENCE=select66.TRAIN+match66.REFERENCE


def stage(home,name):
    if name in REFERENCE:return match66.stage(home,name)
    assert name in select67.TRAIN
    return home/FRESH


def factory(name):
    if name in REFERENCE:return match66.factory(name)
    return select67.operator(name)


def get(home,slot,name,tick):
    doc,p=fit.check(stage(home,name),slot,name)
    return restore(factory(name),p,tick),doc


def verify(home,slot,k):
    if k in REFERENCE:return match66.verify(home,slot,k)
    baseline=match66.verify(home,slot,"Gradient")
    current,_=fit.check(stage(home,k),slot,k)
    for field in ("source","actions"):assert current[field]==baseline[field]
    for field in ("seed","batch","draw","lr","steps","limit","ema","check","weight"):
        assert baseline["stats"][field]==current["stats"][field]
    return current


def run(home,slot):
    configure()
    assert torch.cuda.device_count()==1
    fit.prepare=transport65.prepare
    fit.model=factory
    fit.run(home,home/FRESH,slot,select67.TRAIN)
    for k in select67.TRAIN:verify(home,slot,k)
    print("verified",slot,len(select67.TRAIN),flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==FRESH
    run(Path(home),int(i))
