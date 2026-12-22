"""Definitions for a separate, externally tested confirmation experiment."""
from .cases import PLANS
from observatory.h15 import protocol as P,reader,innovation,fit,formal,screen
from . import clocked,modes,packet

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
    if arm.startswith("Packet."):
        return packet.Packet(reader.geometry(name),data["fit"],reader.group(name),arm.split(".")[1])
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


# The choice among these three is mechanical. No test predictions are read.
NOMINEES=("Clock.Full","Evolution.Joint","Packet.Full")
PREVIOUS=("Dispatch.Soft","Synthesis.Joint","Orbit","Retarded.NoOdd","Co.Raw",
          "Dispatch.NoLaw","Retarded.Resolved","Synthesis.Uniform")
DELETIONS=("Clock.Single","Clock.Only","Clock.Static","Clock.NoPhase",
           "Evolution.OneScale","Evolution.NoTransport","Evolution.NoPhase",
           "Packet.NoStation","Packet.NoSplit","Packet.Flat")
MAIN=NOMINEES+PREVIOUS+DELETIONS+STD+("Lattice",)
STRICT=NOMINEES+PREVIOUS[:5]+("SHRED","FNO","DeepONet","MLP","Lattice","UNet")
ORIGINAL=NOMINEES+PREVIOUS[:4]+("SHRED","FNO","DeepONet","MLP","UNet")
ARMS=dict(both=MAIN,wave=STRICT,flow=STRICT,original=ORIGINAL)
REGIMES=tuple(ARMS)
PIN="a1d887663e6ba3bf9bef683b678010ece77d448bee5630e099f4f4afa7b0ed86"
QUERY_N=1000

def stages(stage):
    return dict(main=("both",),strict=("wave","flow"),reference=("original",))[stage]
STAGES=("main","strict","reference")
def tasks(slot,stage):
    rows=[(mode,name)for mode in stages(stage)for name in PLANS]
    rows=rows[slot%len(rows):]+rows[:slot%len(rows)]
    for j,(mode,name)in enumerate(rows):
        methods=ARMS[mode]
        i=(slot*7+3*j)%len(methods)
        yield mode,name,methods[i:]+methods[:i]
def jobs(stage):
    return {key(mode,name,seed,arm):(slot,mode,name,arm,seed)
            for slot,seed in enumerate(SEEDS)for mode,name,group in tasks(slot,stage)
            for arm in group}
def manifest(root):
    from observatory.h15.ranges import sha
    import json
    b=(root/"blind"/"manifest.json").read_bytes()
    if sha(b)!=PIN:raise ValueError("unregistered cohort")
    return json.loads(b)
def design(root,name):
    from observatory.h15.ranges import read,sha
    import numpy as np
    d=manifest(root)
    f=root/"blind"/(name+".npz")
    if sha(f.read_bytes())!=d["queries"][name]:raise ValueError("input checksum")
    q=read(f)
    if set(q)!={"x"}:raise ValueError("input fields")
    a=q["x"]
    if a.shape!=(QUERY_N,16 if name=="pilot"else 75)or not np.isfinite(a).all():
        raise ValueError("shape")
    return a
