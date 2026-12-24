"""Common frozen trial identity usable on a NumPy-only scoring host.

The source of the roster is the committed trial module, never the set of
submitted files. Literal assignments are parsed without importing Torch.
"""
import ast,json
from pathlib import Path
import numpy as np
from . import material as E
I,H=E.I,E.H
SRC=Path(__file__).resolve().parent
CLOSED="fe2031da27dc6b2497fb2766158280694af266c81801ae8f38eab970f5c406ae"
LOCAL="4092d108b4fb1bf9efa52c84bf959d241198d87b87bff4f5d168c7f8407a4f0f"
CODE="2b9d684f58186ea48f151875c2d538a88e8504d4c31718d38e1cc03f531ffec5"
COUNT=H.FULL+E.SIZE
LAYOUTS=H.MODES
BUDGETS=("time","fixed")
POLICIES=("pilot",*LAYOUTS)
AUX=("Direct","Cascade")
NUMERIC=("Ridge","Nystrom","FullAKR")
REF=("Hold","Trace","TraceJ0",*NUMERIC)
PANELS=("Wave-Layer","Wave-Gauss","Porous","FilterDNS","Collision","Discontinuous","Inclusions")
MAIN=(PANELS[0],PANELS[1],PANELS[4])
WT=np.array([.25,.25,.50])
COUNTS=(480,480,92,536,69,100,100)
START=np.cumsum((0,)+COUNTS)
CUT={k:slice(START[i],START[i+1])for i,k in enumerate(PANELS)}
assert START[-1]==H.FULL
FAMILIES=I.FAMILIES
QUADS=E.NFILE*4
SIZE=QUADS*3


def locked(file,sha):
    if H.checksum(file)!=sha:
        raise ValueError("commitment mismatch: "+str(file))
    return json.loads(file.read_bytes())


def literal(filename,key):
    tree=ast.parse((SRC/filename).read_text(encoding="utf8"))
    return next(ast.literal_eval(n.value)for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(v,ast.Name)and v.id==key for v in n.targets))


SEEDS=literal("trial.py","SEEDS")
NAMES=literal("trial.py","NAMES")
assert len(SEEDS)==len(set(SEEDS))==8 and len(NAMES)==len(set(NAMES))==44
assert NAMES[0]==H.BUS
VERSIONS=("raw","adjusted")
PRIMARY=H.BUS+".adjusted"
READERS=tuple(f"{a}.{v}"for a in NAMES for v in VERSIONS)
RAW=H.BUS+".raw"


def key(mode,arm,seed,budget):
    return f"{mode}_{seed}_{arm}_{budget}"


def tuples():
    for mode in LAYOUTS:
        for seed in SEEDS:
            for arm in NAMES:
                for budget in BUDGETS:
                    yield mode,arm,seed,budget


def extras():
    for mode in LAYOUTS:
        for arm in NUMERIC:
            yield mode+"_"+arm+".npz"
    for mode in I.MODES:
        for a in AUX:
            yield "replay_"+mode+"_844031_"+a+".npz"
    for t in tuples():
        if t[1]==H.BUS:
            yield "frozen_"+key(*t)+".npz"


def permutation():
    # From chronological (panel) order to anonymous forecast row indices.
    v=np.arange(H.FULL)
    for sl,seed in [(slice(0,1588),42987421),(CUT["Collision"],280907),
                    (slice(H.MAIN,H.FULL),23247173)]:
        a=v[sl]
        v[sl]=a[np.random.default_rng(seed).permutation(len(a))]
    v[:H.MAIN]=v[:H.MAIN][H.B.permutation()]
    assert len(np.unique(v))==H.FULL
    return np.argsort(v)


def from_storage(v):
    return v[permutation()]


def core(x):
    return x[...,I.CORE]


def prescribed(primary=True):
    names=READERS+REF
    if primary:
        labels=locked(SRC/"local.json",LOCAL)["controls"]
        names+=tuple("H24."+k for k in labels)
    assert len(names)==len(set(names))
    return names
