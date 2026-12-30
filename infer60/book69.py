"""H69 transfer book with an explicit three-stage information boundary."""
import numpy as np
import torch
from reach53.aperture import N,NAMES,GAPS as ADDRESS
from . import ledger69 as inherited,support69 as sup,adapt68 as ext
from . import choose69 as design,innovation69 as policy,heads69 as adapt
from . import meta69 as meta,fresh69 as bank,episodes69 as data
from .ledger69 import (REGISTER,ORD,FORE,REF,PANELS,RUNS,TICKS,GRID,COUNTS,GAPS,SLOTS,ar,
    tag,layout,plans,units,table,thefile,save,checked,split,history,pilots)

PURCHASE="orders69a"
FORECAST="response69a"
RED="reduce69a"
AUDIT=inherited.INDEPENDENT
STATS="stats69a"
REPORT="report69a"
CORE=adapt.HEADS
SOLVERS=tuple("Fit"+k for k in bank.MODELS)
ANALYTIC=("Secant","Quadrature","Folds","LocalFolds","PastRidge","AnalogsOnly",
          "SimplexFit","SignedMediator","SwapHistory")
NEW=CORE+SOLVERS+ANALYTIC
READERS=NEW+tuple("Old"+s for s in sup.READOUT)
CONTROL=("PastResidual","LocalResidual","PastFlat","Leverage","PastUtility",
         "PilotSource","ShiftLocal","ReversePilot")
SELECT=policy.STRATEGIES+CONTROL
ACTIONS=SELECT+tuple("Old"+k for k in sup.EXPOSURES)
EXTRA=("Uniform","Matched","WithinHole","Hindsight")
ALL=ACTIONS+EXTRA
FIXED=tuple(ACTIONS.index("Old"+k) for k in NAMES)
assert len(READERS)==len(set(READERS))==202 and len(ACTIONS)==len(set(ACTIONS))==85
assert CORE[0]==design.HEAD and SELECT[0]==design.POLICY and len(ALL)==89


def arrays(home,p,g,reg,device):
    z=pilots(home,p,g,reg)
    x,y=history(home,p,g,reg)
    pilot=z.reshape(len(x),-1,27)
    assert pilot.shape[1]==len(GRID[p][2])
    return tuple(torch.as_tensor(v,device=device,dtype=torch.float32)for v in (pilot,x,y))


def pack(v,g,a):
    # Take 75 scalars from *one* layout. No use of neighboring queries.
    x=v.abs().amax(-1,True)
    scale=torch.ldexp(torch.ones_like(x),torch.frexp(x).exponent)
    code=torch.ones_like(scale)
    z=torch.cat((v/scale,code*(ADDRESS.index(g)*6+a),code),-1)
    assert torch.equal(z[...,:75]*scale,v)
    return z,scale


def orderfile(home,slot,tick,p,g):
    return thefile(home/PURCHASE/str(slot),tick+tag(g,p))


def predfile(home,slot,tick,p,g):
    return thefile(home/FORECAST/str(slot),tick+tag(g,p))


def receipts(home,slot,verify=True):
    records=[]
    def add(role,tick,name,d,stamp):
        assert d["file"]==ar.stamp(stamp.with_suffix(".pt"))
        stats=d["stats"]
        records.append(dict(slot=slot,role=role,clock=tick,model=name,
            sha=d["file"],source=d.get("key",d.get("source",d.get("trial"))),
            seed=stats["seed"],train=stats["draw"],steps=stats["used"]["time"][0],
            setup=stats["setup"],time_s=stats["used"]["time"][1],
            updates=stats["used"]["fixed"][0],fixed_s=stats["used"]["fixed"][1],
            batch=stats["batch"],lr=stats["lr"],memory=stats["peak_bytes"],
            parameters=stats["parameters"],total_s=stats["seconds"]))
    for k in bank.MODELS:add("base","both",k,*bank.verify(home,slot,k))
    for t in TICKS:
        for k in CORE:add("adapt",t,k,*meta.verify(home,slot,k,t))
        for k in policy.STRATEGIES:add("choose",t,k,*design.record(home,slot,t,k))
    for role in ("base","adapt","choose"):
        r=[z for z in records if z["role"]==role]
        assert len({(z["train"],z["lr"],z["batch"],z["updates"],z["seed"])for z in r})==1
        for t in set(z["clock"] for z in r):
            assert len({z["source"] for z in r if z["clock"]==t})==1
    assert len(records)==52
    return records


def hashes(r):
    return {d["role"]+"/"+d["clock"]+"/"+d["model"]:d["sha"]for d in r}


def locked(home,h):
    proof=checked(home/PURCHASE/"lock.json",h)
    assert proof["inputs"]==REGISTER and tuple(proof["readers"])==READERS
    assert tuple(proof["choices"])==ACTIONS
    for file,sha in proof["tables"].items():assert ar.stamp(home/PURCHASE/file)==sha
    return proof,inherited.locked(home,proof["original"])


def sealed(home,h):
    proof=checked(home/FORECAST/"seal.json",h)
    lock,old=locked(home,proof["lock"])
    book,check=inherited.sealed(home,proof["original"])
    assert book["lock"]==lock["original"]and old==check and proof["inputs"]==REGISTER
    assert ar.stamp(home/FORECAST/"cost.csv")==proof["timing"]
    return proof,book,lock,old


def purchases(home,slot,t,p,g,lock,old):
    sha=lock["slots"][str(slot)]["files"][t+tag(g,p)]
    q=ar.load(orderfile(home,slot,t,p,g),sha)
    orig=inherited.pick(home,old,slot,t,g,p)
    a=np.column_stack((q["choice"],orig["exterior"],orig["picks"]))
    assert a.dtype==np.uint8 and a.shape==(COUNTS[p],len(ACTIONS)) and a.max()<N
    assert np.array_equal(a[:,0],q["value"].argmax(1))
    assert (a[:,FIXED]==np.arange(6)).all()
    return a,q
