"""Shared, data-free description of the prespecified experiment."""
from pathlib import Path

SEEDS=(3610811,3610817,3610823,3610831,3610843,3610849,3610853,3610859)
CLOCKS=("fixed","time")
BUDGET=dict(steps=32768,batch=128,limit=300.,quantum=512,lr=.00041)
RECORDS=10620
PROFILES=("native","contrast")
FAMILIES=(118784,135168,215040)
COMMON=("March","Transport","Regress","SymWide","LiftNative","PastWideDirect",
        "Conv","Fourier","DeepONet","Attention")
RECENT=("TravelTrim","TravelBig","JetTime","NoVector","FlowJet","Cues",
        "DispDirect","RelayNative","ShellDirect","FloorAux")
SELECT=("Branch","BranchFree","BranchDirect","BranchFlat",
        "Aperture","ApertureFree","ApertureDirect","AperturePast")
ACTIVE=("Chart","ChartPure","Flight","FlightReverse","ChartLoose","ChartDirect",
        "FlightLoose","ChartZero","FlightStatic","ChartBackward","ChartNoFlow","ChartNoLag")
MORE=("ControlWide","Anchor","DynamicCouple","NoStatic","Intense","Recurrent","Cross","SymMetric")
MODELS=ACTIVE+COMMON+SELECT+RECENT+MORE
assert len(MODELS)==len(set(MODELS))==48
assert len(set(SEEDS))==8


def roster(slot):
    return MODELS[(slot*7)%len(MODELS):]+MODELS[:(slot*7)%len(MODELS)]


ADJUST=("Full","Verify","Robust","Model","Identified","Margin","Hard")
NATURAL=("Native","Contrast","Replace","Offset","Affine")
DETAIL=("NoArrival","NoWave","NoFlow","NoCatalog","NoBands","NetOnly",
        "Reverse","NoAgreement","NoClock","NoMeta","Wide","Short","Conservative","Square")
EXPERIMENT=("Chart","ChartDirect","March")
AUDIT=("Early","Impute","Reflect")
TWOSTAGE=tuple(k for k in SELECT+ACTIVE if k!="ApertureDirect")
ORDER=("Ridge","Nystrom","FullAKR")
STANDALONE=("Envelope","Pulse","Edge","Atlas","Catalog","Motion","Arrival","ArrivalReverse")
STAT=("Posterior","Evidence","Scale")
PHASE=("Flip","Delay","Advance")


def columns(name):
    if name=="Free":
        return STANDALONE+ADJUST+DETAIL
    if name in ORDER:return NATURAL+ADJUST
    assert name in MODELS,name
    return NATURAL+ADJUST+(DETAIL if name in EXPERIMENT else ())+(
        AUDIT if name in TWOSTAGE else ())+(PHASE if name.startswith('Flight')else ())


def plans(slot):
    keys=[]
    if slot==0:keys.append(("Free","static"))
    if slot<len(ORDER):keys.append((ORDER[slot],"static"))
    return keys+[(m,c)for m in roster(slot)for c in CLOCKS]


def target(root,slot,name,clock):
    return root/"out"/str(slot)/(name+"_"+clock)


PANELS=("Wave-Layer","Wave-Gauss","Smoke","Star","Tracer","Buoyancy","CBL","Room","Mesh","Nek")
COUNTS=(308,308,200,108,288,288,768,5120,3072,160)
GROUPS=(308,308,8,1,8,8,1,32,1,5)
COMPOUNDS={
    "transfer":dict(Smoke=.5,Tracer=.25,Buoyancy=.25),
    "tide":dict(Tracer=.5,Buoyancy=.5),
    "pressure":{"Wave-Layer":.5,"Wave-Gauss":.5},
    "across":dict(Room=1./3,Smoke=1./3,Tracer=1./6,Buoyancy=1./6)}
LOCAL=("Hold","Trace","TraceJ0","GappyPOD","LSE","Localized",
       "Circular","Spherical","Directed","Drift")
NOMINEE="Chart.Margin"
NATIVE="Chart.Native"
SHARED=COMMON+RECENT+MORE
OPTIONS=("Native","Contrast")+ADJUST
SECONDARY=("Chart.Verify","Chart.Hard","Free.Margin","Flight.Margin","Flight.Native","Chart.Full","Chart.Robust",NATIVE,"Chart.Impute","ChartZero.Native",
           "Free.Verify","Free.Robust","Free.Full","Free.Model","Free.Identified")
INTEREST=("Chart","Flight","FlightReverse","FlightLoose","FlightStatic","ChartPure","ChartZero","ChartDirect","ApertureDirect","Aperture",
          "Branch","March","SymWide","ControlWide","NoStatic","DynamicCouple",
          "TravelTrim","Transport","Regress","Free","FullAKR")
DRAWS=10000
PAIRED=36120371
NAMESPACE="H36_2"
assert sum(COUNTS)==RECORDS


def names(k,choices=None):
    return tuple(k+"."+j for j in (columns(k)if choices is None else choices))


TRAINED=tuple(h for k in MODELS for h in names(k))
STATIC=tuple(h for k in ("Free",)+ORDER for h in names(k))+LOCAL
METHODS=TRAINED+STATIC
assert len(TRAINED)==687 and len(STATIC)==75 and len(set(METHODS))==762
assert NOMINEE in METHODS
assert set(SECONDARY)<=set(METHODS)
assert all(len(plans(i))==96+(i==0)+(i<3)for i in range(8))
PRIOR=tuple(h for k in SHARED for h in names(k,OPTIONS))
MATCHED=tuple(k+".Margin"for k in SHARED)
BARE=tuple(k+".Native"for k in SHARED)
PRACTICAL=PRIOR+LOCAL+names("Free",STANDALONE+ADJUST)+tuple(
             h for k in ORDER for h in names(k,OPTIONS))
CURRENT=tuple(k for k in METHODS if k!=NOMINEE and
              (k in STATIC or k.split(".")[1]in OPTIONS+DETAIL))
POOLS=dict(practical=PRACTICAL,matched=MATCHED,bare=BARE,current=CURRENT,
           static=tuple(k for k in STATIC if k in PRACTICAL),
           trace=("Trace",),stack=("FullAKR.Native",),hold=("Hold",),
           prior=("Free.Identified",),neural=("Free.Margin",),all=tuple(k for k in METHODS if k!=NOMINEE))
assert len(SHARED)==28 and len(PRIOR)==252 and len(PRACTICAL)==304
assert all(set(v)<=set(METHODS)and NOMINEE not in v for v in POOLS.values())


def groups():
    return tuple(k for k in PANELS if k not in ("Star","CBL","Mesh","Nek"))


def files():
    for slot in range(8):
        for name,clock in plans(slot):
            yield slot,name,clock


def manifest():
    return dict(namespace=NAMESPACE,nominee=NOMINEE,models=list(MODELS),
        seeds=list(SEEDS),clocks=list(CLOCKS),budget=BUDGET,families=list(FAMILIES),
        methods=list(METHODS),comparisons={k:list(v)for k,v in POOLS.items()},
        counts=dict(zip(PANELS,COUNTS)),groups=dict(zip(PANELS,GROUPS)),
        summaries=COMPOUNDS,draws=DRAWS,seed=PAIRED)
