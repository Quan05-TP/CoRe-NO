"""Matched pilots and locked controls for conditional risk transfer."""
from .layout import (np,Path,Z,Y,P,H,I,R,Q,WEIGHTS,OLD,MODE,PANELS,LENGTHS,N,CUT,
                     GROUPS,ORDER,UNITS,RESTORE,COUNT,RECORD,TRACES,geometry,
                     transform,matrix,transfer)

NEW=("March","MarchFrozen","MarchInstant","MarchLossless","MarchStanding",
     "MarchFree","MarchNoTail","MarchOnly","MarchThin","MarchNoLift","MarchNoMode",
     "Lift","LiftNative","LiftNoAngle","LiftMean","LiftNoSpan","Shape","NoTravel")
BASELINES=("DynamicCouple","MildCouple","DynamicRateDirect","DynamicRateRef",
           "DynamicSections","DynamicInvariant","DynamicSmall","DynamicPaired",
           "PastDirect","PastWideDirect","PastStable","PastPair","PastWave",
           "SymWide","Symmetric","SymMetric","SymCore","Intense",
           "Recurrent","Cross","Fourier","Conv","DeepONet","Attention","Dense",
           "Operator","Inward","Tangent","Anchor","ControlWide")
FITTED=NEW+BASELINES
ALTERNATE=("NoNet","NoPhase","NoFlow","NoHeat","NoEdge","NoAtlas","OnlyNet","Single",
           "StaticEvidence","NoBands","NoConsensus","NoDynamics","PlainUnits","Global",
           "NoCarrier","NoAperture","LinearAtlas","NoLink","Adaptive","NoScale","NoGate",
           "NoAngle","Reverse","NoRefine","NoMotionMetric","Fine","Broad","Short","Long",
           "HeavyAnchor","WeakAnchor","Square","Atlas","Kernel","Ray","Direct","Carrier",
           "NoTest","Period","NoFamily","Boundary","Certified")
OPTIONS=FITTED+ALTERNATE
ADDED=tuple("Resolve."+k for k in FITTED)
COMPARATORS=tuple("Resolve."+k for k in OPTIONS)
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
    assert len(set(ARMS))==len(ARMS)==844
    assert len(GROUPS)==49 and len(ADDED)==48 and SIZE==5616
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
    return home/("resolve31_"+code[:10])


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
