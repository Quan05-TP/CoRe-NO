"""H18 design. No dependence of model assignment on the test inputs."""
import json
import numpy as np
from ..h15 import formal,fit
from ..h15.ranges import sha,read
from ..h17 import matrix as prev
from . import stock,optim,losses,scout
from .cohort import PLANS,N as QUERY_N

PIN="3fa87c5dc115bf7b40a0a3051116ae4f978109555b55c59d9301a1d4b151f3d8"
DEV_PIN=prev.DEV_PIN
SEEDS=(109809,224911,331719,471035,522803,685227,781953,840661)
PILOT_OFF=716129
BATCH=360
CAL=20.
CAP=93.
FIXED=2048
DEV_CAP=54.
PILOT_CAP=45.
LR=.00135
FUNDING=dict(both=CAP,wave=63.,flow=63.,original=CAP)
ANALYTIC=prev.ANALYTIC
CLOSED=prev.CLOSED
ADAPTED=("Adapted.Recurrent","Adapted.Voronoi","Adapted.Grounded")
STD=prev.STD+ADAPTED
NOMINEES=("Opening.Kinetic","Rim.Joint","Transfer.Joint","Dual.Transfer")
COMPARISONS=("Synthesis.Uniform","Dispatch.Soft","Dispatch.NoLaw","Evolution.Joint","Packet.NoSplit",
             "Path.Coupled","Path.Isolated","Path.Free","Flow.Free","Flow.Joint","Refract.Full",
             "Flow.NoMix","Flow.Equal","Flow.Ballistic","Dispatch.Uniform","Retarded.NoOdd")
DELETIONS=("Opening.Free","Opening.Shallow","Opening.Separate","Opening.Constant","Opening.Scramble",
           "Opening.NoPilot","Opening.NoLag","Opening.KineticUnpaired","Opening.KineticMislinked",
           "Rim.Off","Rim.Exact","Rim.Shuffle","Rim.Flat","Transfer.Untied","Transfer.Single","Transfer.Separate","Transfer.Uniform")
BARE=tuple(k+"Bare"for k in NOMINEES)
EXTRA=("Advance.Kinetic","Pencil.Response","Pencil.Energy","Dual.Kinetic","Dual.NoSite",
       "Dual.NoLocal","Dual.Fixed","Dual.Rim","Dual.Flow","Dual.Free")
MAIN=NOMINEES+COMPARISONS+DELETIONS+BARE+EXTRA+STD
STRICT=NOMINEES+("Dual.Free","Dual.Kinetic","Path.Isolated","Opening.Free","Path.Free","Flow.Joint","Flow.Free","Dispatch.NoLaw","Synthesis.Uniform",
         "FNO","SHRED","UNet","DeepONet","Direct.FNO","Direct.SHRED","Direct.UNet")+ADAPTED
REF=NOMINEES+("Dual.Free","Opening.Free","Flow.Free","Flow.Joint","Path.Free","Dispatch.NoLaw","Synthesis.Uniform")
ARMS=dict(both=MAIN,flow=STRICT,wave=STRICT,original=REF)
STAGES=("main","strict","reference")
REGIMES=tuple(ARMS)
DEV=NOMINEES+("Dual.Free","Dual.Kinetic","Dual.NoSite","Dual.NoLocal","Flow.Free","Flow.Joint","Opening.Free","Opening.Shallow","Opening.Separate",
              "Opening.KineticUnpaired","Opening.KineticMislinked","Rim.Off","Transfer.Untied",
              "Dispatch.NoLaw","Synthesis.Uniform")

def stages(stage):return dict(main=("both",),strict=("wave","flow"),reference=("original",))[stage]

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


def split(arm):
    for kind in ("Bare","Unpaired","Mislinked","Ground","Regret"):
        if arm.endswith(kind):return arm[:-len(kind)],kind
    return arm,"Consistency"

def network(name,arm,data):return scout.make(name,split(arm)[0],data)

def dense(name):
    return name.startswith(("Rim.","Transfer.","Opening.","Pencil.","Advance.",
           "Path.","Refract.","Flow.","Direct.","Adapted.","Relay.","Dual.")) and not name.endswith("Bare")

def counts(mode):
    names=stock.sources(mode)
    def rows(collection):
        n=sum(s in collection for s in names)
        if n and set(names[-n:])-collection.keys():raise ValueError("not trailing")
        return n*BATCH//len(names)
    if BATCH%(2*len(names)):raise ValueError("draws")
    return rows(stock.META),rows(stock.PAIRED)

def count(mode,arm):return counts(mode)[0]if dense(arm)else 0

def fitone(model,data,seed,arm,mode,cap,t0):
    n=count(mode,arm)
    links=counts(mode)[1]
    npaired=links*len(stock.sources(mode))//BATCH
    many=losses.dense_rows(data,npaired)if n else data["fit"]
    method=split(arm)[1]
    def objective(model,z,y):return losses.learn(model,z,y,n,links,method)
    return optim.train(model,many,data["dev"],seed,arm,cap=cap,
        base=fit.elapsed(t0),batch=BATCH,limit=600000,formal=True,fixed_steps=FIXED,
        warm_lr=LR,anneal=True,objective=objective if n else None,npaired=npaired)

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
