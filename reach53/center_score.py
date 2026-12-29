"""Precommitted contrasts common to eight learned seeds and all three panels."""
import sys
from pathlib import Path
import numpy as np
from . import center_plan as plan
from .center_plan import METHODS,PANELS,UNITS,ARMS,TICKS,NOMINEE,ARCHIVED
from .center_blind import seal
from .archive import get,put,stamp
from .witness_score import (costs,reduce,collapse,diagnostics,results,contrast,macro,DEEP,
                            BENCHMARKS,APPLICATION,design,rows)

KEYS=("NoProductFocus","Partition","CenterOnly")
RIVALS={"FullSet":tuple(m for m in METHODS if m!=NOMINEE),
        "Original62":ARCHIVED,"Readers20":BENCHMARKS+("DeepONet","DeepOdd"),
        "Readers12":APPLICATION}
RIVALS.update({k:(k,) for k in ARMS[1:]+("NoProduct","Flow","RelayPlain","DeepONet","Witness","AKR")})
PAIRS=dict(NoProductFocus=("NoProduct","LeadOnly","EqualFocus"),RelayFocus=("RelayPlain",),
           FlowFocus=("Flow",),Partition=("NoProduct",),CenterOnly=("NoProductFocus",),
           LeadOnly=("NoProduct",),EqualFocus=("NoProduct",))
assert len(RIVALS["FullSet"])==69 and len(ARCHIVED)==62 and len(RIVALS["Readers20"])==20


def analysis(dest,reps=10000):
    scores=[]
    changes=[]
    sample=design(reps=reps,seed=4633311,sizes=dict(zip(PANELS,UNITS)))
    for tick in TICKS:
        raw={}
        for panel in PANELS:
            with np.load(dest/f"{panel}{tick}.npz",allow_pickle=False)as f:raw[panel]=f["cost"]
            for tag in ("all","gap4","gap8","gap14"):
                scores.extend(diagnostics(collapse(raw[panel],tag),tick,tag,panel,METHODS))
        for tag in DEEP:
            data=np.stack([results(sample,p,collapse(raw[p],tag),METHODS)for p in PANELS])
            scores.extend(macro(data,tick,tag,METHODS))
            def emit(k,rivals):
                changes.extend(contrast(data,tick,tag,"row",k,rivals,METHODS,PANELS))
            emit(NOMINEE,RIVALS)
            for m,refs in PAIRS.items():emit(m,{k:(k,)for k in refs})
            del data
    return scores,changes


def assess(changes,eligible):
    rows=[q for q in changes if q["method"]==NOMINEE and q["reference"]=="FullSet"]
    assert len(rows)==len(DEEP)*len(TICKS)*(1+len(PANELS))
    main=[q for q in rows if q["panel"]=="Macro"]
    wins=[p for p in PANELS if all(q["lo_pc"]>0 for q in rows if q["panel"]==p and q["subset"]=="all")]
    support=[q for q in changes if q["method"]==NOMINEE and q["reference"]in KEYS
             and q["panel"]=="Macro" and q["subset"]=="all"]
    assert len(support)==6 and len(main)==4
    mechanism=all(q["lo_pc"]>0 for q in support)
    passed=eligible and len(wins)>=2 and all(q["passed"]for q in main)
    return dict(eligible=bool(eligible),wins=wins,macro=main,assumptions=support,passed=bool(passed),
                mechanism=bool(mechanism),joint=bool(passed and mechanism))


def run(dest,blind,train,src,base,more,witness,ans,key):
    assert stamp(blind/"sealed.json")==key
    seal(blind,train,src,base,more,witness)
    assert stamp(blind/"sealed.json")==key
    meta=get(src/"manifest.json")
    assert set(meta)==set(PANELS)
    clean=all(m["matched"]==0 and m.get("unique",m["records"])==m["records"]
              and m.get("blocks",m["records"])==m["records"]for m in meta.values())
    files={p+t:reduce(dest,blind,src,ans,p,t,METHODS)for p in PANELS for t in TICKS}
    scores,changes=analysis(dest)
    rows(dest/"costs.csv",list(costs(witness,base,more,blind,(train,plan))))
    rows(dest/"scores.csv",scores)
    rows(dest/"contrasts.csv",changes)
    verdict=assess(changes,clean)
    put(dest/"decision.json",dict(seal=key,panels=files,order=METHODS,**verdict))
    print("passed",verdict["passed"],"mechanism",verdict["mechanism"],flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:9]),sys.argv[9])
