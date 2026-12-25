"""Immutable roster, observation release format and upstream references."""
from pathlib import Path
import json
import zipfile
import numpy as np
from transport28 import plan as Y
P=Y.P
H,I,R,Q=P.H,P.I,P.R,P.Q
WEIGHTS=Y.WEIGHTS
OLD="c7e0fc82868e4f1407ded7676c555f893ce46672feb936b8580b738509798915"
MODE=Y.MODE
PANELS=("Wave-Layer","Wave-Gauss","Periodic","DevitoIn","DevitoOut","Roll")
LENGTHS=(288,288,528,400,320,384)
N=sum(LENGTHS)
CUT={k:slice(sum(LENGTHS[:j]),sum(LENGTHS[:j+1]))for j,k in enumerate(PANELS)}
BOUNDARY=(0,489,865,1356,1626,2102,2401)
MODELS=(0,4,8,12,16,20,24,28,32,36,40,48,56,64,72,80,84,88,92,96,100,104,108,112,116,120,
        130,140,150,160,164,168,172,176,180,184,188,192,194,196,198,200)
# Metadata for scoring only. Operate on the original, restored order.
GEOLOGY=("F3","Fault","GOM","SaltCanopy","SEAM")
GROUPS=dict(CUT)
for k in PANELS[3:5]:
    sl=CUT[k]
    for j,desc in enumerate(("HighSmall","HighLarge","LowSmall","LowLarge")):
        GROUPS[k+desc]=slice(sl.start+j,sl.stop,4)
for j,key in enumerate(GEOLOGY):
    a=CUT["DevitoIn"].start+j*80
    GROUPS["Model"+key]=slice(a,a+80)
for j,key in enumerate(("H0","H1","V0","V1")):
    GROUPS["Roll"+key]=slice(CUT["Roll"].start+j,N,4)

ORDER=np.random.RandomState(291225).permutation(N)
UNITS=Y.UNITS
RESTORE=np.concatenate([np.argsort(ORDER)+N*i for i in range(len(UNITS))])
COUNT=len(RESTORE)
RECORD="all_predictions29.json"
TRACES=Y.TRACES
FITTED=("Wave","Stable","Pair","NoLink","WaveWide","NoSecant","NoEdge","NoTie",
        "Wide","Unpaired","Main","Local","Constant","NoGate","Ratio","Driven",
        "Free","Weighted","WideDirect","Intensive","Direct","SymWide","Symmetric","Recurrent",
        "Cross","Fourier","Conv","DeepONet","Attention","Dense","Operator","Intense",
        "OldFlow","Inward","Anchor","Strong","Mirror","General","ControlWide","Tangent")
OPTIONS=FITTED+("NoPrior","NoPulse","NoRoll","NoWave","Hard","Mean","NoTest","NoStudy","RawOnly",
                "Static","NoPacket","NoDrift","SingleScale","Point","NoShift","NoLearn","NoEmpirical",
                "NoDirectional","NoValue","NoReject","ReversePath","LockSpeed","NoBridge","NoFlank")
ADDED=tuple("Inverse."+k for k in FITTED)
COMPARATORS=tuple("Inverse."+k for k in OPTIONS)
PRIMARY=ADDED[0]
ALIASES={k:PRIMARY for k in COMPARATORS if k not in ADDED}
DETAIL=COMPARATORS+Y.COMPARATORS
STRIP=COMPARATORS+Y.STRIP
FIT_COUNT=len(ADDED)*len(P.SEEDS)
METHODS=COMPARATORS+Y.METHODS
BARE=tuple(a+".network"for a in ADDED)
ARMS=tuple(a+"."+v for a in METHODS for v in R.VERSIONS)+BARE+R.REF
SIZE=len(METHODS)*len(P.SEEDS)*len(P.CLOCKS)
assert N==2208 and COMPARATORS[0]==PRIMARY and len(MODELS)==42


def transform(x):
    assert x.shape==(N,75) and x.dtype==np.float32 and np.isfinite(x).all()
    return np.vstack([np.asarray(x*a+b,dtype="f4") for a,b in UNITS])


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
    yield from Y.jobs(slot)


def parent(item):
    m,a,s=item
    return m,ALIASES.get(a,Y.ALIASES.get(a,a)),s

def inventory():
    return [(j, *q) for j in range(8) for q in jobs(j)]


def check():
    Y.check()
    assert len(set(ARMS))==len(ARMS)==388
    assert len(GROUPS)==23 and len(ADDED)==40 and SIZE==2736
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


def matrix(root, pin):
    return Q.masked(root/"external29", MODE, pin, N)


def transfer(archive, root, pin, digest):
    assert H.checksum(archive) == digest
    folder = root/"external29"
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


def outputs(home, code):
    return home/("pressure29_"+code[:10])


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
    return code if arm in COMPARATORS else Y.upstream(OLD,arm)


def record(home,code,item):
    return P.record(home,upstream(code,item[1]),parent(item))
