"""Blind observation layout and metadata strictly reserved for scoring."""
from pathlib import Path
import json
import zipfile
import numpy as np
from inverse29 import plan as Z

Y,P=Z.Y,Z.P
H,I,R,Q=P.H,P.I,P.R,P.Q
WEIGHTS=Z.WEIGHTS
OLD="230ffddfa96769550e5d2ff7c9c8ac4736d795779649a2ccddad7a74e7f45788"
MODE=Z.MODE
PANELS=("Wave-Layer","Wave-Gauss","Periodic","Devito","Mantle1","Mantle2","AFiD","Cube")
LENGTHS=(384,384,528,328,108,225,25,64)
N=sum(LENGTHS)
CUT={k:slice(sum(LENGTHS[:j]),sum(LENGTHS[:j+1])) for j,k in enumerate(PANELS)}
GROUPS=dict(CUT)
for j,name in enumerate(("HighSmall","HighLarge","LowSmall","LowLarge")):
    GROUPS["Devito"+name]=slice(CUT["Devito"].start+j,CUT["Devito"].stop,4)
for p in ("Mantle1","Mantle2"):
    s=CUT[p]
    for j,r in enumerate(("05","10","15")):
        GROUPS[p+"Step"+r]=slice(s.start+j,s.stop,3)
        GROUPS[p+"Age"+str(j)]=(np.arange(s.start,s.stop).reshape(-1,3,3)[:,j,:]).ravel()
for p,ns in (("AFiD",(14,7,4)),("Cube",(32,32))):
    for j,n in enumerate(ns):
        b=CUT[p].start+sum(ns[:j])
        GROUPS[p+("Step"+str(j+1)if p=="AFiD"else ("XZ","XY")[j])]=slice(b,b+n)
ORDER=np.random.RandomState(30261225).permutation(N)
UNITS=Z.UNITS
RESTORE=np.concatenate([np.argsort(ORDER)+N*i for i in range(len(UNITS))])
COUNT=len(RESTORE)
RECORD="all_predictions30.json"
TRACES=Z.TRACES


def geometry():
    assert N==2046 and COUNT==6138 and len(GROUPS)==29
    assert len(np.unique(ORDER))==N
    assert np.array_equal(ORDER[RESTORE[:N]],np.arange(N))
    groups=np.arange(N)
    for k,v in GROUPS.items():
        assert len(groups[v])>0 and len(groups[v])==len(set(groups[v]))
    assert np.array_equal(np.concatenate([groups[v]for v in CUT.values()]),groups)


def transform(x):
    assert x.shape==(N,75) and x.dtype==np.float32 and np.isfinite(x).all()
    return np.vstack([np.asarray(x*a+b,dtype="f4") for a,b in UNITS])


def matrix(root, pin):
    return Q.masked(root/"external30", MODE, pin, N)


def transfer(archive, root, pin, digest):
    assert H.checksum(archive) == digest
    folder = root/"external30"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == [MODE+".npy", "locked.json"]
        assert z.testzip() is None
        for key in z.namelist():
            f = folder/key
            b = z.read(key)
            if not f.exists():
                with f.open("xb") as fp:
                    fp.write(b)
            assert f.read_bytes() == b
    x = matrix(root, pin)
    assert I.tag(x) == json.loads((folder/"locked.json").read_bytes())["arrays"][MODE]["array"]
    check()
    return I.tag(x)


NEW=("DynamicCouple","Couple","MildCouple","DynamicAmplify","MildAmplify",
     "HeavyRateDirect","DynamicRateDirect","DynamicRateRef","DynamicOldRate","DynamicNoMotion",
     "DynamicNoLevel","DynamicInvariant","DynamicSmall","DynamicForce","DynamicSections",
     "DynamicPaired","RawDynamicCouple","CarryEvolve","CarryInstant","CarryNoRotation",
     "CarryDualPoint","CarryDetach","CarryStaticOnly","CouncilTied","CouncilFlow","CouncilConnected")
BASELINES=("SymWide","Symmetric","SymMetric","SymCore","RawSymWide","Intense","Recurrent",
           "Cross","Fourier","Conv","DeepONet","Attention","Dense","Operator","OldFlow",
           "Inward","PastWave","PastPair","PastStable","Tangent","Anchor","ControlWide")
FITTED=NEW+BASELINES
ALTERNATE=("NoTrust","Fixed","Rough","Residual","Absolute","Global","Bands","Full",
           "NoSignals","NoGeometry","NoDrift","NoNet","NoShot","NoPrior","NoFlank",
           "NoAperture","NoCap","DropNorm","Squared","Direct","Fluids","Plane","Reverse",
           "Rigid","Lock","Packet","Ricker","Points","Dephase","FlipPeriod",
           "Propagation","Aperture","Convective","Interpolate","Linear","RawPath","Ray","Before",
           "NoJoint","Profile","Observe","Symmetry")
OPTIONS=FITTED+ALTERNATE
ADDED=tuple("Escape."+k for k in FITTED)
COMPARATORS=tuple("Escape."+k for k in OPTIONS)
PRIMARY=ADDED[0]
ALIASES={k:PRIMARY for k in COMPARATORS if k not in ADDED}
DETAIL=COMPARATORS+Z.DETAIL
STRIP=COMPARATORS+Z.STRIP
FIT_COUNT=len(ADDED)*len(P.SEEDS)
METHODS=COMPARATORS+Z.METHODS
BARE=tuple(a+".network"for a in ADDED)+Z.BARE
ARMS=tuple(a+"."+v for a in METHODS for v in R.VERSIONS)+BARE+R.REF
SIZE=len(METHODS)*len(P.SEEDS)*len(P.CLOCKS)

def training(slot):
    assert slot in range(8)
    return [(MODE,ADDED[(j+slot)%len(ADDED)],P.SEEDS[slot])for j in range(len(ADDED))]


def jobs(slot):
    for i,item in enumerate(training(slot)):
        for b in P.CLOCKS:
            yield slot,i,item,b
    for arm,source in ALIASES.items():
        i=next(i for i,t in enumerate(training(slot)) if t[1]==source)
        for b in P.CLOCKS:
            yield slot,i,(MODE,arm,P.SEEDS[slot]),b
    yield from Z.jobs(slot)


def parent(item):
    m,a,s=item
    return (m,ALIASES.get(a,a),s) if a in COMPARATORS else Z.parent(item)

def inventory():
    return [(j, *q) for j in range(8) for q in jobs(j)]


def check():
    Z.check()
    geometry()
    assert len(set(ARMS))==len(ARMS)==616
    assert len(GROUPS)==29 and len(ADDED)==48 and SIZE==4176
    assert set(ADDED) <= set(COMPARATORS)
    for j in range(8):
        fits = training(j)
        for slot,i,item,b in jobs(j):
            if item[1] in COMPARATORS:
                assert slot==j and fits[i]==parent(item)
    pairs = inventory()
    assert all(len(list(jobs(j))) == SIZE//8 for j in range(8))
    assert all(m == MODE for slot, source, _, (m,a,s), b in pairs)
    expected = {((MODE,a,s),b) for a in METHODS for s in P.SEEDS for b in P.CLOCKS}
    assert len(pairs) == len(expected) == SIZE
    assert expected == {q[-2:] for q in pairs}
    assert np.array_equal(ORDER[RESTORE[:N]], np.arange(N))
    assert np.array_equal(np.sort(RESTORE),np.arange(COUNT))



def outputs(home, code):
    return home/("escape30_"+code[:10])


def names():
    records = {R.key(*item,b) for _,_,i,item,b in inventory()}
    numeric = {MODE+"_"+a+".npz" for a in R.NUMERIC}
    assert len(records) == SIZE
    return {k+".npz" for k in records} | numeric, {k+".json" for k in records}, numeric

def pin(home,code):
    here=Path(__file__).resolve().parents[1]
    assert here==home/("src"+code[:10]) and H.checksum(here/"pins.sha256")==code
    for line in (here/"pins.sha256").read_text().splitlines():
        h,k=line.split("  ")
        assert H.checksum(here/k)==h



def upstream(code,arm):
    return code if arm in COMPARATORS else Z.upstream(OLD,arm)


def record(home,code,item):
    return P.record(home,upstream(code,item[1]),parent(item))
