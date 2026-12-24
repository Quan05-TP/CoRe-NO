"""One manifest for training, deployment and the label-free audit on H26."""
from pathlib import Path
from . import material as Q
from continuum25 import roster as R
H,I = Q.H,Q.I
SRC=Path(__file__).resolve().parent
SEEDS,MODES,CLOCKS=R.SEEDS,R.LAYOUTS,R.BUDGETS
OPTIONS = ("Flow","NoPhase","NoBand","Wrong","NoClock","Ablate","Lead","Linear",
           "NoTransport","Scalar","NoVariance","NoPair","NoBank","Thin","Low","Shallow")
ADDED = tuple("Observer."+arm for arm in OPTIONS)
ALL = ADDED + R.NAMES
NOMINEE = ADDED[0]
CHOICE = NOMINEE+".raw"
FIT_COUNT = len(ADDED)*len(MODES)*len(SEEDS)
NFORECAST = len(ALL)*len(MODES)*len(SEEDS)*2
READERS = tuple(a+"."+v for a in ALL for v in R.VERSIONS)
assert len(set(READERS))==len(ALL)*2 and CHOICE in READERS


def jobs(slot,arms=ADDED):
    assert slot in range(8) and len(arms)%4==0
    j=slot//2
    out=[]
    for cycle in range(2):
        for group in range(len(arms)//4):
            order=(0,2,1,3) if cycle else (0,1,2,3)
            for k in order:
                a=4*group+(k+j+group+cycle)%4
                seed=SEEDS[4*cycle+(j+group+2*cycle)%4]
                out.append((MODES[slot%2],arms[a],seed))
    return out


def alljobs(slot):
    for names in (ADDED,R.NAMES):
        yield from enumerate(jobs(slot,names))


def inventory():
    for slot in range(8):
        for i,item in alljobs(slot):
            for budget in CLOCKS:
                yield slot,i,item,budget


def check():
    for names in (ADDED,R.NAMES):
        assert all(len(jobs(j,names))==2*len(names) for j in range(8))
        for j in range(0,8,2):
            left=jobs(j,names)
            right=jobs(j+1,names)
            assert all(a[1:]==b[1:] for a,b in zip(left,right))
        tasks=[q for j in range(8) for q in jobs(j,names)]
        assert len(set(tasks))==len(tasks)==len(names)*16
        assert set(tasks)=={(m,a,s) for m in MODES for a in names for s in SEEDS}
    seen = [R.key(*q,b) for j,i,q,b in inventory()]
    assert len(set(seen))==len(seen)==NFORECAST


def fit_root(home,code):
    return home/("trial_"+code[:10])


def predict_root(home,code):
    return home/("blind_"+code[:10])


def record(home,code,item):
    m,a,s=item
    tag=H.TRAIN if a in R.NAMES else code
    return fit_root(home,tag)/f"{m}_{s}_{a}.json"


if __name__=="__main__":
    check()
    print("new", FIT_COUNT,"fits",NFORECAST,"forecasts",CHOICE)
