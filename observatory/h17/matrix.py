"""Precommitted H17 design. Exposure masks and source assignments are disjoint."""
from pathlib import Path
import json,time
import numpy as np
import torch
from ..h15 import formal,fit
from ..h15.ranges import sha,read
from ..h16 import blind_protocol as H
from . import tryfit,stock
from .cohort import PLANS,N as QUERY_N

PIN="6b7ce544f954bfbe862f46ef04aae64c7fb04d73715fb84bc3884ec8cf285706"
DEV_PIN="62f7edec1b858dd99059be8ea09143f3c89d63557fdc8d14d6977e0f87acf806"
SEEDS=(105101,230135,380156,451771,531891,617591,723431,847081)
PILOT_OFF=507001
BATCH=320
CAL=20.
CAP=105.
FIXED=2048
DEV_CAP=58.
PILOT_CAP=48.
LR=.00135
FUNDING=dict(both=CAP,wave=67.,flow=67.,original=CAP,unforced=CAP)
ANALYTIC=H.ANALYTIC+("BoundedAKR",)
CLOSED=H.CLOSED+("BoundedAKR",)
MATCHED=("Direct.FNO","Direct.UNet","Direct.DeepONet","Direct.SHRED","Direct.MLP")
STD=H.STD+MATCHED
NOMINEES=("Path.Coupled","Refract.Full","Flow.Joint")
DENSE=("Path.Free","Flow.Free")
COMPARISONS=("Synthesis.Uniform","Dispatch.Soft","Dispatch.NoLaw","Dispatch.Uniform",
             "Synthesis.Joint","Retarded.NoOdd","Retarded.Resolved",
             "Evolution.Joint","Packet.NoSplit","Packet.Flat","Clock.Single","Lattice","Co.Raw")
DELETIONS=("Path.Isolated","Path.Shuffled","Path.Static","Path.Flat",
           "Refract.NoDistance","Refract.NoMix","Refract.NoTime","Refract.NoPilot","Refract.Frozen",
           "Flow.Equal","Flow.NoMix","Flow.NoDistance","Flow.NoStation","Flow.Ballistic")
BARE=("Path.CoupledBare","Refract.FullBare","Flow.JointBare")
MAIN=NOMINEES+DENSE+DELETIONS+BARE+COMPARISONS+STD
STRICT=NOMINEES+DENSE+("SHRED","FNO","DeepONet","UNet","Synthesis.Uniform","Dispatch.Soft",
   "Retarded.NoOdd","Evolution.Joint","Packet.NoSplit","Clock.Single","Lattice")+MATCHED[:2]
REF=NOMINEES+("Synthesis.Uniform","Dispatch.Soft","Evolution.Joint","Packet.NoSplit","Flow.Free","Path.Free")
ARMS=dict(both=MAIN,flow=STRICT,wave=STRICT,original=REF,unforced=REF)
STAGES=("main","strict","reference")
REGIMES=tuple(ARMS)
DEV=NOMINEES+DENSE+("Flow.Equal","Path.Isolated","Flow.NoDistance","Refract.NoDistance",
                  "Synthesis.Uniform","Dispatch.Soft","Packet.NoSplit","Evolution.Joint","Retarded.NoOdd")

def stages(stage):return dict(main=("both",),strict=("wave","flow"),reference=("original","unforced"))[stage]

def tasks(slot,stage):
    pairs=[(m,n)for m in stages(stage)for n in PLANS]
    for j,(mode,name)in enumerate(pairs[slot%len(pairs):]+pairs[:slot%len(pairs)]):
        lib=ARMS[mode]
        i=(slot*11+j*7)%len(lib)
        yield mode,name,lib[i:]+lib[:i]
key=formal.key
def jobs(stage):
    return {key(mode,name,seed,arm):(slot,mode,name,arm,seed)
        for slot,seed in enumerate(SEEDS)for mode,name,lib in tasks(slot,stage)for arm in lib}

def network(name,arm,data):
    if arm.startswith("Direct."):
        from . import dense as D
        return D.Comparator(arm.split(".")[1],H.reader.geometry(name))
    return tryfit.network(name,arm[:-4]if arm.endswith("Bare")else arm,data)

def dense(name):
    return name.startswith(("Path.","Refract.","Flow.","Direct.")) and not name.endswith("Bare")

def count(mode,arm):
    names=stock.sources(mode)
    n=sum(s in stock.META for s in names)
    if not dense(arm):return 0
    if n and set(names[-n:])-stock.META.keys():raise ValueError("not trailing")
    return n*BATCH//len(names)

def fitone(model,data,seed,arm,mode,cap,t0):
    n=count(mode,arm)
    many=stock.supervised(data)if n else data["fit"]
    def objective(model,z,y):return model.loss(z,y,n)
    return fit.train(model,many,data["dev"],seed,arm,cap=cap,
        base=fit.elapsed(t0),batch=BATCH,limit=600000,formal=True,fixed_steps=FIXED,
        warm_lr=LR,anneal=True,objective=objective if n else None)

def manifest(root):
    b=(root/"blind"/"manifest.json").read_bytes()
    if sha(b)!=PIN:raise ValueError("unregistered cohort")
    return json.loads(b)
def design(root,name):
    d=manifest(root)
    p=root/"blind"/(name+".npz")
    if sha(p.read_bytes())!=d["queries"][name]:raise ValueError("query changed")
    q=read(p)
    if set(q)!={"x"}:raise ValueError("query fields")
    a=q["x"]
    if a.shape!=(QUERY_N,16 if name=="pilot"else 75)or not np.isfinite(a).all():
        raise ValueError("query size")
    return a
