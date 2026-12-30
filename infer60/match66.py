"""Preserve all H65 paired draws. Only new readers receive new fits."""
import sys
from pathlib import Path
import torch
from reach53.budget import configure
from reach53.frontier_train import restore
from . import fit,match65,select65,select66,transport65

FRESH="reader66a"
H53=match65.H53
REFERENCE=select65.TRAIN+match65.REFERENCE


def stage(home,name):
    if name in REFERENCE:return match65.stage(home,name)
    assert name in select66.TRAIN
    return home/FRESH


def factory(name):
    if name in REFERENCE:return match65.factory(name)
    return select66.operator(name)


def get(home,slot,name,tick):
    doc,p=fit.check(stage(home,name),slot,name)
    return restore(factory(name),p,tick),doc


def verify(home,slot,k):
    if k in REFERENCE:return match65.verify(home,slot,k)
    baseline=match65.verify(home,slot,"Gradient")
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
    fit.run(home,home/FRESH,slot,select66.TRAIN)
    for k in select66.TRAIN:verify(home,slot,k)
    print("verified",slot,len(select66.TRAIN),flush=True)


if __name__=="__main__":
    job,i,home=sys.argv[1:]
    assert job==FRESH
    run(Path(home),int(i))
