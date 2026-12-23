"""H19 design. No dependence of model assignment on the test inputs."""
import json
import numpy as np
from ..h15 import formal,fit
from ..h15.ranges import sha,read
from ..h18 import matrix as prev,optim,losses
from . import stock,geometry,pilot,response
PLANS=geometry.PLANS
QUERY_N=1140

PIN="794075fb9aeaa70788043bd31a2eb0e42e2889a7afd6d896df2a17a2b5786dec"
DEV_PIN="50d723097daeebebbbf58e7a238ed71f49eddc1029cee318b973d550d5e04714"
SEEDS=(124231,201449,305937,408521,523211,640997,751759,877811)
PILOT_OFF=719453
BATCH=384
CAL=20.
CAP=85.
FIXED=1536
DEV_CAP=48.
PILOT_CAP=42.
LR=.00135
FUNDING=dict(both=CAP,wave=58.,flow=58.,original=CAP)
ANALYTIC=prev.ANALYTIC
CLOSED=prev.CLOSED
ADAPTED=prev.ADAPTED
STD=prev.STD
NOMINEES=("Arrival.Fixed","Arrival.Joint","Passage.Fixed","Passage.Rigid","Caustic.Joint","Shelter.Joint")
COMPARISONS=("Synthesis.Uniform","Dispatch.Soft","Dispatch.NoLaw","Evolution.Joint","Packet.NoSplit",
             "Path.Coupled","Path.Isolated","Path.Free","Flow.Free","Flow.Joint","Refract.Full",
             "Dispatch.Uniform","Dual.Transfer","Dual.Free","Dual.Kinetic","Rim.Joint","Transfer.Joint",
             "Opening.Free","Opening.Kinetic","Dual.Rim","Dual.NoSite","Transfer.Untied")
DELETIONS=("Arrival.Flat","Arrival.Reverse","Arrival.Separate","Arrival.Mixed","Arrival.Frozen",
           "Gate.Frozen","Gate.Separate","Gate.Single","Gate.Flat",
           "Passage.Separate","Passage.Sharp","Passage.Even","Passage.Reset","Passage.Frozen",
           "Passage.FixedUnpaired","Passage.FixedMislinked",
           "Scenarios.Free","Scenarios.Mean","Scenarios.Equal","Scenarios.Point",
           "Fiber.Exact","Fiber.Blind","Ray.Off","Symbol.Equal",
           "Shelter.Shrink","Shelter.All","Shelter.Fixed","Shelter.Mean","Shelter.Tangent","Shelter.Deferred",
           "Caustic.Static","Caustic.Sharp","Caustic.Independent","Caustic.Separate","Caustic.Constant",
           "Gate.JointUnpaired","Gate.JointMislinked","Arrival.FixedUnpaired","Arrival.FixedMislinked")
BARE=tuple(k+"Bare"for k in NOMINEES)
EXTRA=("Response.Joint","Match.Joint","Cone.Joint","Gate.Joint","Ray.Joint","Symbol.Joint",
       "Scenarios.Joint","Fiber.Joint","Meridian.Joint","Passage.Joint")
MAIN=NOMINEES+COMPARISONS+DELETIONS+BARE+EXTRA+STD
STRICT=NOMINEES+("Dual.Transfer","Dual.Free","Path.Isolated","Opening.Free","Opening.Kinetic","Path.Free",
                 "Flow.Joint","Flow.Free","Dispatch.NoLaw","Synthesis.Uniform","FNO","SHRED","UNet","DeepONet",
                 "Direct.FNO","Direct.SHRED","Direct.UNet")+ADAPTED
REF=NOMINEES+("Dual.Transfer","Dual.Free","Flow.Free","Flow.Joint","Path.Free","Dispatch.NoLaw","Synthesis.Uniform")
ARMS=dict(both=MAIN,flow=STRICT,wave=STRICT,original=REF)
STAGES=("main","strict","reference")
REGIMES=tuple(ARMS)
DEV=NOMINEES+("Dual.Transfer","Dual.Free","Flow.Free","Flow.Joint","Transfer.Joint","Gate.Joint",
    "Passage.Reset","Passage.Sharp","Symbol.Joint","Symbol.Equal","Scenarios.Joint","Scenarios.Free",
    "Fiber.Joint","Shelter.Shrink","Caustic.Static","Arrival.Flat","Arrival.Separate","Arrival.Mixed",
    "Dispatch.NoLaw","Synthesis.Uniform")
NEW=("Response.","Match.","Arrival.","Gate.","Ray.","Meridian.","Passage.","Symbol.","Scenarios.","Fiber.","Caustic.","Shelter.")
SWITCHES={"Caustic.Joint":("static","independent","reverse","flat","separate","sharp","swap","constant","counter"),
          "Shelter.Joint":("reverse","flat","mean","median","shrink","invert","fixed","all","noscale"),
          "Fiber.Joint":("blind","only","static","exact","negate","invert","equal","mean","roll"),
          "Passage.Fixed":("sharp","reset","rigid","counter","flat","reverse","separate"),
          "Passage.Rigid":("sharp","reset","even","flat","reverse","separate"),
          "Ray.Joint":("off","flip","wrong","uniform","linear","reverse","flat"),
          "Symbol.Joint":("wave","drift","separate","misalign","switch","equal","reverse","flat"),
          "Scenarios.Joint":("wave","drift","equal","switch","mean","hard","flat","reverse"),
          "Scenarios.Free":("wave","drift","equal","switch","mean","hard","flat","reverse","tied"),
          "Meridian.Joint":("static","magnitude","separate","flat","reverse"),
          "Arrival.Fixed":("reverse","separate","mixed","flat","frozen"),
          "Arrival.Joint":("reverse","fixed","mixed","separate"),
          "Gate.Joint":("reverse","blind","single","separate","noflow","even","invert")}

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

def network(name,arm,data):
    label=split(arm)[0]
    if label.startswith(NEW):return response.build(name,label,data)
    return pilot.make(name,label,data)

def dense(name):
    return (name.startswith(NEW+("Cone.",)) or prev.dense(name)) and not name.endswith("Bare")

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
