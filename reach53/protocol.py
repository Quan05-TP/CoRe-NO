"""Reservation constants for the independent evaluation, fixed before retrieval."""
from .catalogue import NAMES, CELLS, GROUPS, WEIGHTS, descriptor
from .schedule import SEARCH, COSTS, TUNESEEDS, SEEDS
from .recoverable import TRIALS
from .kernel import KINDS
from .actions import POLICY

NOMINEE="RelayPlain"
CHALLENGER="Resolve"
READERS=(NOMINEE,"Lift")
NEURAL=SEARCH+TRIALS
ALL=NEURAL+KINDS
APPLICATION=("GatedOdd","Position","Senseiver","SHRED","MaskedFNO","FLRONet")+KINDS
BENCHMARKS=APPLICATION+("Lift","NoProduct","EnergyOnly","Bridge","DeepHead","NoShrink")
OTHERS=tuple(q for q in ALL if q!=NOMINEE)
DECISION="Paired"
POLICIES=("Original","Fixed","Uniform","Variance","Law")+POLICY
MILESTONES=("time","fixed")
REPLICATES=10000
RESAMPLE=5317529
COVERAGE=.90
TOLERANCE=1.01
CHECKS=("main","far","shift","long","forecast1","forecast2","noisy","missing","cross")
METADATA="f1c02a8279e19412d58b9fc3721c235f43550f20b6eb435c89b777ccd72a4ffd"
assert len(ALL)==len(set(ALL))==48 and len(NEURAL)==42 and len(OTHERS)==47
assert set(READERS)<=set(NEURAL)and len(set(POLICIES))==11
assert set(COSTS)==set(MILESTONES)


def groups():
    out={key:[]for key in CHECKS}
    for j,(layout,lag,corrupt)in enumerate(CELLS):
        mode,g,s,h,d,c=descriptor(layout,lag,corrupt)
        if c!="clean":out[c].append(j)
        elif lag:
            if mode=="main":out["forecast"+str(lag)].append(j)
        else:
            out[mode].append(j)
            if mode=="main"and g==14:out["far"].append(j)
    assert [len(out[k])for k in CHECKS]==[12,4,6,6,12,12,12,12,1]
    return out


def manifest():
    return dict(nominee=NOMINEE,challenger=CHALLENGER,neural=NEURAL,others=OTHERS,
                application=APPLICATION,benchmarks=BENCHMARKS,panels=NAMES,
                weights=WEIGHTS.tolist(),families=GROUPS,clocks=MILESTONES,readers=READERS,
                choice=DECISION,policies=POLICIES,reps=REPLICATES,rng=RESAMPLE,
                coverage=COVERAGE,tolerance=TOLERANCE,headers=METADATA,
                cells=[descriptor(*q)for q in CELLS],groups=groups(),
                seeds=SEEDS,tuning=TUNESEEDS)


if __name__=="__main__":
    import json
    from hashlib import sha256
    raw=json.dumps(manifest(),sort_keys=True,allow_nan=False)+"\n"
    print(sha256(raw.encode()).hexdigest())
