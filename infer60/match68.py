"""Preserve all H67 paired draws. Only new readers receive new fits."""
import sys
from pathlib import Path
import torch
from reach53.budget import configure
from reach53.frontier_train import restore
from . import fit,match67,select67,select68,transport65

FRESH="reader68a"
H53=match67.H53
REFERENCE=select67.TRAIN+match67.REFERENCE


def stage(home,name):
    if name in REFERENCE:return match67.stage(home,name)
    assert name in select68.TRAIN
    return home/FRESH


def factory(name):
    if name in REFERENCE:return match67.factory(name)
    return select68.operator(name)


def get(home,slot,name,tick):
    doc,p=fit.check(stage(home,name),slot,name)
    return restore(factory(name),p,tick),doc


def verify(home,slot,k):
    if k in REFERENCE:return match67.verify(home,slot,k)
    baseline=match67.verify(home,slot,"Gradient")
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
    fit.run(home,home/FRESH,slot,select68.TRAIN)
    for k in select68.TRAIN:verify(home,slot,k)
    print("verified",slot,len(select68.TRAIN),flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==FRESH
    run(Path(home),int(i))
