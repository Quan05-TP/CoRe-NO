"""Definitions for a separate, externally tested confirmation experiment."""
from .cases import PLANS
from observatory.h15 import protocol as P,reader,innovation,fit,formal,screen
from . import clocked,modes

SEEDS=(12763,20149,32411,44771,50833,61043,71147,85109)
PILOT_OFF=400011
BATCH=384
FIXED=2048
LR=.00135
CAP=100.
EXCLUSION=66.
CAL=22.
PILOT_CAP=48.
EARLY="early"
ANALYTIC=P.ANALYTIC
CLOSED=P.CLOSED
STD=P.STANDARD
FUNDING={"both":CAP,"wave":EXCLUSION,"flow":EXCLUSION,"original":CAP}

def network(name,arm,data):
    if arm=="Probe":return screen.make(name,"Sym"if reader.group(name)==8 else "Thermal")
    if arm.startswith(("Clock.","Evolution.")):
        model=clocked.Clock if arm.startswith("Clock.")else modes.Evolution
        return model(reader.geometry(name),innovation.products(data["fit"]),reader.group(name),arm.split(".")[1])
    return reader.make(name,arm,data)

def key(mode,layout,seed,method):
    return formal.key(mode,layout,seed,method)

def fitone(model,data,seed,arm,cap,t0,steps=500000):
    return fit.train(model,data["fit"],data["dev"],seed,arm,cap=cap,
        base=fit.elapsed(t0),batch=BATCH,limit=steps,formal=True,fixed_steps=FIXED,
        warm_lr=LR,anneal=True)
